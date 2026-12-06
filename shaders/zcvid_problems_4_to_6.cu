// zcvid_problems_4_to_6.cu - Production CUDA C++ Compute Kernels & Host Wrappers
// GPU Compute Kernels for Category 2 (Problems #4, #5, #6), wave-size-agnostic:
//
//   1. CS_KvCertBlockScan       (blockDim = 64):  Problem #4 O(d) centroid projection
//   2. CS_KvCertGlobalDecide    (blockDim = 256): Problem #4 XI.3 R_inf/R_2 + Top-k decide
//   3. CS_SpecTreeFlatContract  (blockDim = 256): Problem #5 branchless T_2 contraction
//   4. CS_J2TubularTopKExtract  (blockDim = 256): Problem #6 parallel tubular wall filter
//   5. CS_J2TubularDeltaCascade (blockDim = 64):  Problem #6 output-sensitive delta-cascade

#include <cuda_runtime.h>
#include <stdint.h>
#include <math.h>

namespace zcvid {
namespace gpu_ai {

static constexpr float ZC_INF_F = 1e30f;

// =========================================================================
// KERNEL 1 (Problem #4, Pass 1): CS_KvCertBlockScan
// =========================================================================
__global__ void CS_KvCertBlockScan(
    const float*  __restrict__ dq,           // [dim]
    const float*  __restrict__ centroids,    // [num_blocks * dim]
    const float4* __restrict__ block_geom,   // [b] = (radius_key, var_key, max_key_norm, delta_k_inf)
    const float4* __restrict__ block_score,  // [b] = (y_sel_min, y_unsel_max, delta_k_frob, 0)
    const uint2*  __restrict__ block_cnt,    // [b] = (token_count, selected_count)
    float4*       __restrict__ block_scan,   // [b] = (c_b, eta_b, lo_sel, hi_unsel)
    uint32_t num_blocks,
    uint32_t dim,
    float    inv_sqrt_d,
    float    norm_dq,
    float    norm_qp) {
    __shared__ float gs_dot[64];

    const uint32_t b   = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    if (b >= num_blocks) return;

    float partial = 0.0f;
    const uint32_t base = b * dim;
    for (uint32_t i = tid; i < dim; i += 64u) {
        partial += dq[i] * centroids[base + i];
    }
    gs_dot[tid] = partial;
    __syncthreads();

    #pragma unroll
    for (uint32_t stride = 32u; stride > 0u; stride >>= 1u) {
        if (tid < stride) gs_dot[tid] += gs_dot[tid + stride];
        __syncthreads();
    }

    if (tid == 0u) {
        float4 geom  = block_geom[b];
        float4 sc    = block_score[b];
        uint2  cnt   = block_cnt[b];

        float c_b     = inv_sqrt_d * gs_dot[0];
        float dk_inf  = fmaxf(0.0f, geom.w);
        float eta_raw = inv_sqrt_d * (norm_dq * geom.x + norm_qp * dk_inf);
        float fp_pad  = 1e-5f * (1.0f + fabsf(c_b) + eta_raw + inv_sqrt_d * norm_qp * geom.z);
        float eta_b   = eta_raw + fp_pad;

        float lo_sel   = (cnt.y > 0u)    ? (sc.x + c_b - eta_b) :  ZC_INF_F;
        float hi_unsel = (cnt.y < cnt.x) ? (sc.y + c_b + eta_b) : -ZC_INF_F;
        block_scan[b]  = make_float4(c_b, eta_b, lo_sel, hi_unsel);
    }
}

// =========================================================================
// KERNEL 2 (Problem #4, Pass 2): CS_KvCertGlobalDecide
// =========================================================================
__global__ void CS_KvCertGlobalDecide(
    const float4* __restrict__ block_scan,
    const float4* __restrict__ block_geom,
    const float4* __restrict__ block_score,
    const uint2*  __restrict__ block_cnt,
    float4*       __restrict__ global_cert,  // [2]
    uint32_t*     __restrict__ decisions,    // [num_blocks]
    uint32_t num_blocks,
    uint32_t total_tokens,
    float    inv_sqrt_d,
    float    norm_dq,
    float    norm_qp,
    float    r_inf,
    float    r_l2) {
    __shared__ float gs_lo[256];
    __shared__ float gs_hi[256];
    __shared__ float gs_minlo[256];
    __shared__ float gs_maxhi[256];
    __shared__ float gs_sumcb[256];
    __shared__ float gs_b2sq[256];

    const uint32_t tid = threadIdx.x;
    float t_lo = ZC_INF_F, t_hi = -ZC_INF_F, t_minlo = ZC_INF_F, t_maxhi = -ZC_INF_F, t_sumcb = 0.0f;

    for (uint32_t b = tid; b < num_blocks; b += 256u) {
        float4 scan = block_scan[b];
        uint2  cnt  = block_cnt[b];
        t_lo    = fminf(t_lo, scan.z);
        t_hi    = fmaxf(t_hi, scan.w);
        t_minlo = fminf(t_minlo, scan.x - scan.y);
        t_maxhi = fmaxf(t_maxhi, scan.x + scan.y);
        t_sumcb += static_cast<float>(cnt.x) * scan.x;
    }

    gs_lo[tid] = t_lo; gs_hi[tid] = t_hi; gs_minlo[tid] = t_minlo;
    gs_maxhi[tid] = t_maxhi; gs_sumcb[tid] = t_sumcb;
    __syncthreads();

    #pragma unroll
    for (uint32_t s = 128u; s > 0u; s >>= 1u) {
        if (tid < s) {
            gs_lo[tid]    = fminf(gs_lo[tid],    gs_lo[tid + s]);
            gs_hi[tid]    = fmaxf(gs_hi[tid],    gs_hi[tid + s]);
            gs_minlo[tid] = fminf(gs_minlo[tid], gs_minlo[tid + s]);
            gs_maxhi[tid] = fmaxf(gs_maxhi[tid], gs_maxhi[tid + s]);
            gs_sumcb[tid] += gs_sumcb[tid + s];
        }
        __syncthreads();
    }

    const float L_star  = gs_lo[0];
    const float U_bar   = gs_hi[0];
    const float eps_inf = 0.5f * (gs_maxhi[0] - gs_minlo[0]);
    const float c_bar   = (total_tokens > 0u) ? (gs_sumcb[0] / static_cast<float>(total_tokens)) : 0.0f;

    const float s2_dq2 = (inv_sqrt_d * inv_sqrt_d) * (norm_dq * norm_dq);
    float t_b2sq = 0.0f;
    for (uint32_t b = tid; b < num_blocks; b += 256u) {
        float4 scan = block_scan[b];
        float4 geom = block_geom[b];
        float4 sc   = block_score[b];
        uint2  cnt  = block_cnt[b];
        float  dc   = scan.x - c_bar;
        float  qsq  = static_cast<float>(cnt.x) * (dc * dc) + s2_dq2 * geom.y;
        float  qtm  = sqrtf(fmaxf(0.0f, qsq));
        float  fk   = (sc.z > 0.0f) ? sc.z : (sqrtf(static_cast<float>(cnt.x)) * fmaxf(0.0f, geom.w));
        float  ktm  = inv_sqrt_d * norm_qp * fk;
        float  bl2  = qtm + ktm + 1e-5f * (1.0f + qtm + ktm);
        t_b2sq += bl2 * bl2;
    }
    gs_b2sq[tid] = t_b2sq;
    __syncthreads();

    #pragma unroll
    for (uint32_t s = 128u; s > 0u; s >>= 1u) {
        if (tid < s) gs_b2sq[tid] += gs_b2sq[tid + s];
        __syncthreads();
    }

    const float b2_eff  = sqrtf(fmaxf(0.0f, gs_b2sq[0]));
    const bool  dir_ok  = (L_star > U_bar);
    const bool  linf_ok = (r_inf > 0.0f) && (eps_inf < r_inf * (1.0f - 1e-5f));
    const bool  l2_ok   = (r_l2  > 0.0f) && (b2_eff  < r_l2  * (1.0f - 1e-5f));
    const bool  glob_ok = dir_ok || linf_ok || l2_ok;

    if (tid == 0u) {
        uint32_t flags = (glob_ok ? 1u : 0u) | (dir_ok ? 2u : 0u) | (linf_ok ? 4u : 0u) | (l2_ok ? 8u : 0u);
        global_cert[0] = make_float4(L_star, U_bar, eps_inf, b2_eff);
        global_cert[1] = make_float4(static_cast<float>(flags), r_inf, r_l2, c_bar);
    }

    for (uint32_t b = tid; b < num_blocks; b += 256u) {
        float4 scan = block_scan[b];
        uint2  cnt  = block_cnt[b];
        uint32_t dec = 0u;
        if (glob_ok)                          dec = 3u;
        else if (cnt.y == 0u && scan.w < L_star) dec = 1u;
        else if (cnt.y == cnt.x && scan.z > U_bar) dec = 2u;
        decisions[b] = dec;
    }
}

// =========================================================================
// KERNEL 3 (Problem #5): CS_SpecTreeFlatContract
// =========================================================================
__device__ __forceinline__ uint32_t t2_compose(uint32_t child_fn, uint32_t anc_fn) {
    uint32_t a0 = anc_fn & 1u;
    uint32_t a1 = (anc_fn >> 1u) & 1u;
    uint32_t h0 = (child_fn >> a0) & 1u;
    uint32_t h1 = (child_fn >> a1) & 1u;
    return (h1 << 1u) | h0;
}

__global__ void CS_SpecTreeFlatContract(
    const uint4* __restrict__ nodes_in,      // [num_trees * tree_stride]: (parent, depth, flags, float_bits(lp))
    const uint2* __restrict__ tree_meta,     // [num_trees]: (node_count, max_depth)
    uint32_t*    __restrict__ dec_out,       // [num_trees * tree_stride]
    uint4*       __restrict__ best_out,      // [num_trees]: (best_idx, best_depth, float_bits(best_lp), rounds)
    uint32_t num_trees,
    uint32_t tree_stride,
    uint32_t contract_mode,
    uint32_t root_val) {
    __shared__ uint32_t gs_anc[2][256];
    __shared__ uint32_t gs_fn[2][256];
    __shared__ uint32_t gs_bdepth[256];
    __shared__ float    gs_blp[256];
    __shared__ uint32_t gs_bidx[256];

    const uint32_t tree = blockIdx.x;
    const uint32_t tid  = threadIdx.x;
    if (tree >= num_trees) return;

    const uint2 meta      = tree_meta[tree];
    const uint32_t N      = (meta.x < tree_stride ? meta.x : tree_stride) < 256u
                                ? (meta.x < tree_stride ? meta.x : tree_stride)
                                : 256u;
    const uint32_t max_d  = meta.y;
    const uint32_t base   = tree * tree_stride;

    uint32_t node_depth = 0u;
    float    node_lp    = -ZC_INF_F;
    uint32_t anc0       = 0u;
    uint32_t fn0        = 2u;

    if (tid < N) {
        uint4 nd = nodes_in[base + tid];
        uint32_t parent = (tid == 0u) ? 0u : ((nd.x < N) ? nd.x : (N - 1u));
        node_depth      = nd.y;
        uint32_t flags  = nd.z;
        node_lp         = __uint_as_float(nd.w);

        uint32_t acc   = flags & 1u;
        uint32_t par   = (flags >> 2u) & 1u;
        uint32_t f_acc = acc << 1u;
        uint32_t f_z2  = (tid == 0u) ? 2u : (1u + par);
        anc0 = parent;
        fn0  = (contract_mode != 0u) ? f_z2 : f_acc;
    }

    gs_anc[0][tid] = anc0;
    gs_fn[0][tid]  = fn0;
    __syncthreads();

    uint32_t cur = 0u, rounds = 0u, span = 1u;
    #pragma unroll
    for (uint32_t r = 0u; r < 8u; ++r) {
        uint32_t nxt = 1u - cur;
        uint32_t a   = gs_anc[cur][tid];
        uint32_t fv  = gs_fn[cur][tid];
        uint32_t fa  = gs_fn[cur][a];
        uint32_t aa  = gs_anc[cur][a];
        gs_anc[nxt][tid] = aa;
        gs_fn[nxt][tid]  = t2_compose(fv, fa);
        __syncthreads();
        cur = nxt;
        if (span < max_d) {
            span <<= 1u;
            rounds++;
        }
    }

    const uint32_t dec = (gs_fn[cur][tid] >> (root_val & 1u)) & 1u;
    if (tid < N) dec_out[base + tid] = dec;

    const bool alive = (tid < N) && (dec != 0u);
    gs_bdepth[tid] = alive ? node_depth : 0u;
    gs_blp[tid]    = alive ? node_lp    : -ZC_INF_F;
    gs_bidx[tid]   = alive ? tid        : 0u;
    __syncthreads();

    #pragma unroll
    for (uint32_t s = 128u; s > 0u; s >>= 1u) {
        if (tid < s) {
            uint32_t da = gs_bdepth[tid], db = gs_bdepth[tid + s];
            float    la = gs_blp[tid],    lb = gs_blp[tid + s];
            uint32_t ia = gs_bidx[tid],   ib = gs_bidx[tid + s];
            bool take_b = (db > da) || (db == da && lb > la);
            gs_bdepth[tid] = take_b ? db : da;
            gs_blp[tid]    = take_b ? lb : la;
            gs_bidx[tid]   = take_b ? ib : ia;
        }
        __syncthreads();
    }

    if (tid == 0u) {
        best_out[tree] = make_uint4(gs_bidx[0], gs_bdepth[0], __float_as_uint(gs_blp[0]), rounds);
    }
}

// =========================================================================
// KERNELS 4 & 5 (Problem #6): Tubular Top-k Extract + Delta-Cascade
// =========================================================================
__device__ __forceinline__ uint32_t j2_hash_node(uint32_t x) {
    x ^= x >> 16u;
    x *= 0x7feb352du;
    x ^= x >> 15u;
    return x;
}

__device__ __forceinline__ float j2_eval_kernel(float d_v, float tau, float c_band, uint32_t mode) {
    float x = d_v / tau;
    if (mode == 0u) return 0.5f * expf(-x) / tau;
    if (mode == 1u) {
        float norm = fmaxf(1e-7f, 1.0f - expf(-c_band));
        return 0.5f * expf(-x) / (tau * norm);
    }
    float ex     = expf(-x);
    float sech_x = (2.0f * ex) / (1.0f + ex * ex);
    float base   = 0.5f * (sech_x * sech_x) / tau;
    if (mode == 2u) return base;
    float e2c = expf(-2.0f * c_band);
    float tc  = fmaxf(1e-7f, (1.0f - e2c) / (1.0f + e2c));
    return base / tc;
}

__global__ void CS_J2TubularTopKExtract(
    const float* __restrict__ y_in,
    const uint4* __restrict__ vmeta_in,    // [v] = (pos, in_mis, u_star, blk_count)
    uint32_t*    __restrict__ wall_cnt,    // [1] atomic counter
    uint4*       __restrict__ walls_q,     // [top_k_cap] = (v, u_star, float_bits(d_v), bucket)
    uint32_t num_verts,
    uint32_t top_k_cap,
    float    tau,
    float    c_band) {
    const uint32_t v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= num_verts) return;

    const uint4 vm = vmeta_in[v];
    if (vm.y != 0u || vm.z == 0xFFFFFFFFu) return;

    const uint32_t u_star = vm.z;
    const float    d_v    = fmaxf(0.0f, y_in[u_star] - y_in[v]);
    const float    cutoff = c_band * fmaxf(tau, 1e-6f);
    if (d_v > cutoff) return;

    const uint32_t slot = atomicAdd(&wall_cnt[0], 1u);
    if (slot < top_k_cap) {
        uint32_t bkt = static_cast<uint32_t>((d_v / fmaxf(cutoff, 1e-12f)) * 256.0f);
        if (bkt > 255u) bkt = 255u;
        walls_q[slot] = make_uint4(v, u_star, __float_as_uint(d_v), bkt);
    }
}

__device__ __forceinline__ uint32_t j2_touch_vertex(
    uint4* ht_buf,
    const uint4* vmeta,
    uint32_t ht_base,
    uint32_t mask,
    uint32_t node,
    int32_t  delta,
    uint32_t* newly_queued) {
    *newly_queued = 0u;
    uint32_t h = j2_hash_node(node) & mask;
    for (uint32_t probe = 0u; probe <= mask; ++probe) {
        uint32_t idx = ht_base + ((h + probe) & mask);
        uint4 entry = ht_buf[idx];
        if (entry.w == 0u) {
            uint32_t base_blk = vmeta[node].w;
            uint32_t nb = static_cast<uint32_t>(static_cast<int32_t>(base_blk) + delta);
            ht_buf[idx] = make_uint4(node, nb, 1u, 1u);
            *newly_queued = 1u;
            return idx;
        }
        if (entry.x == node) {
            entry.y = static_cast<uint32_t>(static_cast<int32_t>(entry.y) + delta);
            if (entry.z == 0u) {
                entry.z = 1u;
                *newly_queued = 1u;
            }
            ht_buf[idx] = entry;
            return idx;
        }
    }
    return 0xFFFFFFFFu;
}

__device__ __forceinline__ void j2_heap_push(
    uint2* heap_buf, uint32_t heap_base, uint32_t* heap_sz, uint32_t cap,
    uint32_t pos_key, uint32_t node) {
    if (*heap_sz >= cap) return;
    uint32_t i = (*heap_sz)++;
    while (i > 0u) {
        uint32_t p = (i - 1u) >> 1u;
        uint2 pe = heap_buf[heap_base + p];
        if (pe.x <= pos_key) break;
        heap_buf[heap_base + i] = pe;
        i = p;
    }
    heap_buf[heap_base + i] = make_uint2(pos_key, node);
}

__device__ __forceinline__ uint2 j2_heap_pop(
    uint2* heap_buf, uint32_t heap_base, uint32_t* heap_sz) {
    uint2 top = heap_buf[heap_base];
    uint32_t n = --(*heap_sz);
    if (n > 0u) {
        uint2 last = heap_buf[heap_base + n];
        uint32_t i = 0u;
        for (uint32_t guard = 0u; guard < 32u; ++guard) {
            uint32_t l = (i << 1u) + 1u;
            if (l >= n) break;
            uint32_t r = l + 1u;
            uint32_t c = l;
            uint2 lc = heap_buf[heap_base + l];
            if (r < n) {
                uint2 rc = heap_buf[heap_base + r];
                if (rc.x < lc.x) { c = r; lc = rc; }
            }
            if (last.x <= lc.x) break;
            heap_buf[heap_base + i] = lc;
            i = c;
        }
        heap_buf[heap_base + i] = last;
    }
    return top;
}

__global__ void CS_J2TubularDeltaCascade(
    const float*    __restrict__ reward_in,
    const uint4*    __restrict__ vmeta_in,
    const uint32_t* __restrict__ adj_off,
    const uint32_t* __restrict__ adj_nbr,
    const uint32_t* __restrict__ fwd_off,
    const uint32_t* __restrict__ fwd_nbr,
    const uint4*    __restrict__ walls_q,
    uint2*          __restrict__ heap_buf,      // [num_walls * scratch_cap]
    uint4*          __restrict__ ht_buf,        // [num_walls * scratch_cap]
    float4*         __restrict__ wall_grad_out, // [num_walls] = (w_val, delta_F, flips, overflow)
    uint32_t num_verts,
    uint32_t num_walls,
    uint32_t scratch_cap,
    float    tau_in,
    float    c_band,
    uint32_t kernel_mode) {
    const uint32_t wi = blockIdx.x * blockDim.x + threadIdx.x;
    if (wi >= num_walls) return;

    const uint32_t cap       = (scratch_cap >= 16u) ? scratch_cap : 16u;
    const uint32_t mask      = cap - 1u;
    const uint32_t ht_base   = wi * cap;
    const uint32_t heap_base = wi * cap;

    for (uint32_t ci = 0u; ci < cap; ++ci) {
        ht_buf[ht_base + ci] = make_uint4(0u, 0u, 0u, 0u);
    }

    const uint4    wq     = walls_q[wi];
    const uint32_t v      = wq.x;
    const uint32_t u_star = wq.y;
    const float    d_v    = __uint_as_float(wq.z);
    const uint32_t p_u    = vmeta_in[u_star].x;

    float    delta_F  = reward_in[v];
    uint32_t flips    = 1u;
    uint32_t heap_sz  = 0u;
    uint32_t overflow = 0u;

    for (uint32_t e = adj_off[v]; e < adj_off[v + 1u]; ++e) {
        uint32_t x = adj_nbr[e];
        if (x == v || x >= num_verts) continue;
        uint32_t px = vmeta_in[x].x;
        if (px < p_u) continue;
        uint32_t nq = 0u;
        uint32_t slot = j2_touch_vertex(ht_buf, vmeta_in, ht_base, mask, x, 1, &nq);
        if (slot == 0xFFFFFFFFu) { overflow = 1u; break; }
        if (nq != 0u) {
            if (heap_sz >= cap) { overflow = 1u; break; }
            j2_heap_push(heap_buf, heap_base, &heap_sz, cap, px, x);
        }
    }

    while (heap_sz > 0u && overflow == 0u) {
        uint2 item = j2_heap_pop(heap_buf, heap_base, &heap_sz);
        uint32_t w = item.y;

        uint32_t h = j2_hash_node(w) & mask;
        uint32_t cur_blk = 0u;
        for (uint32_t pr = 0u; pr <= mask; ++pr) {
            uint4 ent = ht_buf[ht_base + ((h + pr) & mask)];
            if (ent.w != 0u && ent.x == w) { cur_blk = ent.y; break; }
        }

        uint32_t new_in = (cur_blk == 0u) ? 1u : 0u;
        uint32_t old_in = vmeta_in[w].y;
        if (new_in == old_in) continue;

        flips++;
        int32_t delta_blk = (new_in != 0u) ? 1 : -1;
        delta_F += (new_in != 0u) ? reward_in[w] : -reward_in[w];

        for (uint32_t e2 = fwd_off[w]; e2 < fwd_off[w + 1u]; ++e2) {
            uint32_t x = fwd_nbr[e2];
            if (x == v) continue;
            uint32_t nq2 = 0u;
            uint32_t slot2 = j2_touch_vertex(ht_buf, vmeta_in, ht_base, mask, x, delta_blk, &nq2);
            if (slot2 == 0xFFFFFFFFu) { overflow = 1u; break; }
            if (nq2 != 0u) {
                if (heap_sz >= cap) { overflow = 1u; break; }
                j2_heap_push(heap_buf, heap_base, &heap_sz, cap, vmeta_in[x].x, x);
            }
        }
    }

    const float tau   = fmaxf(tau_in, 1e-6f);
    const float k_val = j2_eval_kernel(d_v, tau, c_band, kernel_mode);
    const float w_val = (overflow == 0u) ? (k_val * delta_F) : 0.0f;
    wall_grad_out[wi] = make_float4(w_val, delta_F, static_cast<float>(flips), static_cast<float>(overflow));
}

// =========================================================================
// Host Launch Wrappers (C ABI friendly)
// =========================================================================
inline cudaError_t launch_kv_cert(
    const float* d_dq, const float* d_centroids, const float4* d_geom,
    const float4* d_score, const uint2* d_cnt, float4* d_scan, float4* d_global,
    uint32_t* d_decisions, uint32_t num_blocks, uint32_t dim, uint32_t total_tokens,
    float inv_sqrt_d, float norm_dq, float norm_qp, float r_inf, float r_l2,
    cudaStream_t stream = nullptr) {
    if (num_blocks == 0u) return cudaSuccess;
    CS_KvCertBlockScan<<<num_blocks, 64u, 0, stream>>>(
        d_dq, d_centroids, d_geom, d_score, d_cnt, d_scan,
        num_blocks, dim, inv_sqrt_d, norm_dq, norm_qp);
    CS_KvCertGlobalDecide<<<1u, 256u, 0, stream>>>(
        d_scan, d_geom, d_score, d_cnt, d_global, d_decisions,
        num_blocks, total_tokens, inv_sqrt_d, norm_dq, norm_qp, r_inf, r_l2);
    return cudaGetLastError();
}

inline cudaError_t launch_spec_tree_contract(
    const uint4* d_nodes, const uint2* d_meta, uint32_t* d_dec, uint4* d_best,
    uint32_t num_trees, uint32_t tree_stride, uint32_t mode, uint32_t root_val,
    cudaStream_t stream = nullptr) {
    if (num_trees == 0u) return cudaSuccess;
    CS_SpecTreeFlatContract<<<num_trees, 256u, 0, stream>>>(
        d_nodes, d_meta, d_dec, d_best, num_trees, tree_stride, mode, root_val);
    return cudaGetLastError();
}

inline cudaError_t launch_j2_tubular_extract_and_cascade(
    const float* d_y, const float* d_reward, const uint4* d_vmeta,
    const uint32_t* d_adj_off, const uint32_t* d_adj_nbr,
    const uint32_t* d_fwd_off, const uint32_t* d_fwd_nbr,
    uint32_t* d_wall_cnt, uint4* d_walls_q, uint2* d_heap_buf, uint4* d_ht_buf,
    float4* d_wall_grad, uint32_t num_verts, uint32_t top_k_cap, uint32_t num_walls_hint,
    uint32_t scratch_cap, float tau, float c_band, uint32_t kernel_mode,
    cudaStream_t stream = nullptr) {
    if (num_verts == 0u) return cudaSuccess;
    uint32_t g1 = (num_verts + 255u) / 256u;
    CS_J2TubularTopKExtract<<<g1, 256u, 0, stream>>>(
        d_y, d_vmeta, d_wall_cnt, d_walls_q, num_verts, top_k_cap, tau, c_band);
    if (num_walls_hint > 0u) {
        uint32_t g2 = (num_walls_hint + 63u) / 64u;
        CS_J2TubularDeltaCascade<<<g2, 64u, 0, stream>>>(
            d_reward, d_vmeta, d_adj_off, d_adj_nbr, d_fwd_off, d_fwd_nbr,
            d_walls_q, d_heap_buf, d_ht_buf, d_wall_grad,
            num_verts, num_walls_hint, scratch_cap, tau, c_band, kernel_mode);
    }
    return cudaGetLastError();
}

} // namespace gpu_ai
} // namespace zcvid
