#ifndef ZCVID_RDO_J2_H
#define ZCVID_RDO_J2_H

/*
 * zcvid_rdo_j2.h - Problem #6 (Quasi-Linear O(|E| log n) Tubular J_2 Wall
 *                  Extractor) & Problem #10 (ZcCompactTree Tile Quadtree /
 *                  CTU Hierarchy Helpers) for zcvid.
 *
 * Strictly header-only ISO C11, zero mutable globals, zero per-call malloc
 * once zc_j2_workspace_t is initialized.
 */

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "zcmath_vendor/zcvid_j2_tubular_fast.h"
#include "zcmath_vendor/zcvid_stack_advances.h"

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================================
 * 1. CSR Graph Adapters & Feasibility Helpers (Problem #6)
 * ========================================================================= */

/*
 * Converts an n-vertex bitmask adjacency table adj_mask[0..n-1] (n <= 64)
 * into a symmetric CSR graph (adj_off[n+1], adj_nbr[nbr_cap]).
 * Self-loops (u == v) and bits >= n are ignored.
 */
static inline bool zcvid_rdo_j2_csr_from_u64_masks(const uint64_t *adj_mask,
                                                   size_t n,
                                                   uint32_t *adj_off,
                                                   uint32_t *adj_nbr,
                                                   size_t nbr_cap,
                                                   size_t *out_directed_edges) {
    if (!adj_off || (n > 0u && !adj_mask) || n > 64u) return false;
    uint64_t valid_mask = (n == 64u) ? ~0ULL : ((n == 0u) ? 0ULL : ((1ULL << n) - 1ULL));
    size_t ec = 0u;
    adj_off[0] = 0u;
    for (size_t u = 0u; u < n; ++u) {
        uint64_t m = adj_mask[u] & valid_mask & ~(1ULL << u);
        for (size_t v = 0u; v < n; ++v) {
            if ((m & (1ULL << v)) != 0ULL) {
                if (adj_nbr && ec < nbr_cap) {
                    adj_nbr[ec] = (uint32_t)v;
                } else if (adj_nbr || ec >= nbr_cap) {
                    return false;
                }
                ec++;
            }
        }
        adj_off[u + 1u] = (uint32_t)ec;
    }
    if (out_directed_edges) *out_directed_edges = ec;
    return true;
}

/*
 * Builds a 4-neighbor 2D tile conflict grid CSR graph with n = rows * cols
 * vertices (requires adj_off[n + 1] and adj_nbr[4 * n]).
 */
static inline bool zcvid_rdo_j2_build_grid_csr(uint32_t rows,
                                               uint32_t cols,
                                               uint32_t *adj_off,
                                               uint32_t *adj_nbr,
                                               size_t nbr_cap,
                                               size_t *out_directed_edges) {
    if (!adj_off || !adj_nbr) return false;
    uint64_t n64 = (uint64_t)rows * (uint64_t)cols;
    if (n64 > (uint64_t)UINT32_MAX) return false;
    uint32_t n = (uint32_t)n64;
    size_t ec = 0u;
    for (uint32_t r = 0u; r < rows; ++r) {
        for (uint32_t c = 0u; c < cols; ++c) {
            uint32_t u = r * cols + c;
            adj_off[u] = (uint32_t)ec;
            if (r > 0u) {
                if (ec >= nbr_cap) return false;
                adj_nbr[ec++] = (r - 1u) * cols + c;
            }
            if (r + 1u < rows) {
                if (ec >= nbr_cap) return false;
                adj_nbr[ec++] = (r + 1u) * cols + c;
            }
            if (c > 0u) {
                if (ec >= nbr_cap) return false;
                adj_nbr[ec++] = r * cols + (c - 1u);
            }
            if (c + 1u < cols) {
                if (ec >= nbr_cap) return false;
                adj_nbr[ec++] = r * cols + (c + 1u);
            }
        }
    }
    adj_off[n] = (uint32_t)ec;
    if (out_directed_edges) *out_directed_edges = ec;
    return true;
}

/* Verifies hard conflict-graph feasibility (theta_e^2 = 0) on CSR graph. */
static inline bool zcvid_rdo_j2_is_feasible_csr(const uint8_t *in_mis,
                                                const uint32_t *adj_off,
                                                const uint32_t *adj_nbr,
                                                size_t n) {
    if (!in_mis || !adj_off || (adj_off[n] > 0u && !adj_nbr)) return false;
    for (size_t u = 0u; u < n; ++u) {
        if (!in_mis[u]) continue;
        for (uint32_t e = adj_off[u]; e < adj_off[u + 1u]; ++e) {
            uint32_t v = adj_nbr[e];
            if ((size_t)v < n && in_mis[v]) return false;
        }
    }
    return true;
}

/* Zero-malloc wrapper around zc_j2_tubular_fast_grad_ws using caller workspace. */
static inline zc_j2_fast_res_t zcvid_rdo_j2_extract_and_grad(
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
    return zc_j2_tubular_fast_grad_ws(
        y, reward, adj_off, adj_nbr, n, tau, c_band, top_k, kernel_mode,
        ws, out_in_mis, out_grad_y, out_walls, out_walls_cap);
}

/* =========================================================================
 * 2. ZcCompactTree Quadtree & CTU Hierarchy Helpers (Problem #10)
 * ========================================================================= */

/*
 * Encodes a 32x32 tile quadtree hierarchy into ZcCompactTree (2.097 bits/node).
 * - If q_split == NULL: builds full 21-node quadtree (1 root + 4 quadrants + 16 8x8 cells).
 * - If q_split != NULL: inserts 4 quadrants under root (nodes 2..5); for each
 *   quadrant q with q_split[q] != 0, inserts 4 8x8 leaves under node (2 + q).
 * Returns true iff construction succeeds and zc_compact_verify_invariants passes.
 */
static inline bool zcvid_compact_build_tile_quadtree(ZcCompactTree *tree,
                                                     const uint8_t q_split[4]) {
    if (!tree) return false;
    zc_compact_init_root(tree); /* node 1 = 32x32 tile root */
    uint32_t q_ids[4];
    for (uint32_t q = 0u; q < 4u; ++q) {
        q_ids[q] = zc_compact_insert_leaf(tree, 1u, q);
        if (q_ids[q] == ZC_COMPACT_NULL_NODE) return false;
    }
    for (uint32_t q = 0u; q < 4u; ++q) {
        if (!q_split || q_split[q] != 0u) {
            for (uint32_t s = 0u; s < 4u; ++s) {
                if (zc_compact_insert_leaf(tree, q_ids[q], s) == ZC_COMPACT_NULL_NODE) {
                    return false;
                }
            }
        }
    }
    return zc_compact_verify_invariants(tree);
}

static inline bool zcvid_compact_build_full_quadtree21(ZcCompactTree *tree) {
    return zcvid_compact_build_tile_quadtree(tree, NULL);
}

/*
 * Encodes a multi-tile CTU quadtree forest (up to 2047 total nodes) into ZcCompactTree
 * in strict BFS level order so parent IDs remain stable across levels:
 *   - Node 1: frame super-root
 *   - Level 1: num_tiles tile nodes under super-root
 *   - Level 2: 4 quadrant nodes per tile where tile_split32 == NULL || tile_split32[t] != 0
 *   - Level 3: 4 8x8 leaf nodes per split quadrant where tile_q_splits == NULL || tile_q_splits[t*4+q] != 0
 */
static inline bool zcvid_compact_build_ctu_forest(ZcCompactTree *tree,
                                                  uint32_t num_tiles,
                                                  const uint8_t *tile_split32,
                                                  const uint8_t *tile_q_splits) {
    if (!tree || num_tiles == 0u || num_tiles > 512u) return false;
    uint32_t total_nodes = 1u + num_tiles;
    for (uint32_t t = 0u; t < num_tiles; ++t) {
        if (!tile_split32 || tile_split32[t] != 0u) {
            total_nodes += 4u;
            for (uint32_t q = 0u; q < 4u; ++q) {
                if (!tile_q_splits || tile_q_splits[(size_t)t * 4u + q] != 0u) {
                    total_nodes += 4u;
                }
            }
        }
    }
    if (total_nodes > 2047u) return false;

    zc_compact_init_root(tree);
    uint32_t tile_ids[512];
    for (uint32_t t = 0u; t < num_tiles; ++t) {
        tile_ids[t] = zc_compact_insert_leaf(tree, 1u, t);
        if (tile_ids[t] == ZC_COMPACT_NULL_NODE) return false;
    }

    uint32_t quad_ids[512 * 4];
    for (uint32_t t = 0u; t < num_tiles; ++t) {
        if (!tile_split32 || tile_split32[t] != 0u) {
            for (uint32_t q = 0u; q < 4u; ++q) {
                uint32_t qid = zc_compact_insert_leaf(tree, tile_ids[t], q);
                if (qid == ZC_COMPACT_NULL_NODE) return false;
                quad_ids[t * 4u + q] = qid;
            }
        }
    }

    for (uint32_t t = 0u; t < num_tiles; ++t) {
        if (!tile_split32 || tile_split32[t] != 0u) {
            for (uint32_t q = 0u; q < 4u; ++q) {
                if (!tile_q_splits || tile_q_splits[(size_t)t * 4u + q] != 0u) {
                    uint32_t qid = quad_ids[t * 4u + q];
                    for (uint32_t s = 0u; s < 4u; ++s) {
                        if (zc_compact_insert_leaf(tree, qid, s) == ZC_COMPACT_NULL_NODE) {
                            return false;
                        }
                    }
                }
            }
        }
    }
    return zc_compact_verify_invariants(tree);
}

#ifdef __cplusplus
}
#endif

#endif /* ZCVID_RDO_J2_H */
