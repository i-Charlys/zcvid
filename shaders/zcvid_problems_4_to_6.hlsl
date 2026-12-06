// zcvid_problems_4_to_6.hlsl - D3D11 Compute Shaders (cs_5_0) & Vulkan HLSL
// GPU Compute Kernels for Category 2 (Problems #4, #5, #6):
//
//   1. CS_KvCertBlockScan     [numthreads(64, 1, 1)]
//      Problem #4 (Pass 1): O(d) cooperative centroid dot-product c_b = s*<dq, mu_b>
//      and Cauchy-Schwarz / Pythagoras radius bounds per nonlinear KV-cache block.
//   2. CS_KvCertGlobalDecide  [numthreads(256, 1, 1)]
//      Problem #4 (Pass 2): Global Theorem XI.3 (R_inf, R_2) + directional Top-k
//      reduction emitting sound per-block skip/retain/recompute decisions.
//   3. CS_SpecTreeFlatContract [numthreads(256, 1, 1)]
//      Problem #5: Batched warp-uniform 100% branchless T_2-monoid pointer-jumping
//      contraction over fixed-VRAM flat speculative decoding trees (Saguaro + Tool 7
//      Z_2-affine parity chains), plus parallel deepest-accepted-leaf reduction.
//   4. CS_J2TubularTopKExtract [numthreads(256, 1, 1)]
//      Problem #6 (Pass 1): Parallel tubular-band filter (d(v) <= c * tau) emitting
//      active switching walls (v, u*(v), margin) into a compact queue.
//   5. CS_J2TubularDeltaCascade [numthreads(64, 1, 1)]
//      Problem #6 (Pass 2): Output-sensitive per-wall multi-vertex delta-cascade
//      over forward-oriented DAG CSR using bounded per-wall scratch hash+min-heap,
//      zero float atomics (strictly zero gradient variance).

cbuffer ZcvidProb4To6Params : register(b0) {
    // --- Problem #4: KV-Cache Geometric Invalidation Certificate ---
    uint  kv_num_blocks;
    uint  kv_dim;
    uint  kv_total_tokens;
    float kv_inv_sqrt_d;
    float kv_norm_dq;
    float kv_norm_qp;
    float kv_r_inf;
    float kv_r_l2;

    // --- Problem #5: Fixed-VRAM Flat Speculative Tree Contraction ---
    uint  sp_num_trees;       // Batched speculative trees
    uint  sp_tree_stride;     // Fixed-VRAM node capacity per tree (<= 256 for fused shared)
    uint  sp_contract_mode;   // 0 = Speculative Accept, 1 = Tool 7 Z_2-Affine Parity
    uint  sp_root_val;        // Root state bit (1u)

    // --- Problem #6: Quasi-Linear J_2 Tubular Active-Wall Extractor ---
    uint  j2_num_verts;       // Graph vertex count n
    uint  j2_top_k_cap;       // Max walls emitted into tubular queue
    float j2_tau;             // Tubular smoothing radius tau > 0
    float j2_c_band;          // Cutoff multiplier c (keep d(v) <= c * tau)
    uint  j2_kernel_mode;     // 0=LaplaceRaw, 1=LaplaceRenorm, 2=Sech2Raw, 3=Sech2Renorm
    uint  j2_num_walls;       // Extracted wall count (for Pass 2 dispatch)
    uint  j2_scratch_cap;     // Per-wall hash/heap scratch capacity (power of 2, e.g. 256)
    uint  j2_pad0;
};

// =========================================================================
// Read-Only Shader Resource Views (SRVs: t0..t14)
// =========================================================================
// Problem #4 SRVs
StructuredBuffer<float>  g_kv_dq          : register(t0);  // [dim] query delta q' - q
StructuredBuffer<float>  g_kv_centroids   : register(t1);  // [num_blocks * dim] block centroids mu_b
StructuredBuffer<float4> g_kv_block_geom  : register(t2);  // [b] = (radius_key, var_key, max_key_norm, delta_k_inf)
StructuredBuffer<float4> g_kv_block_score : register(t3);  // [b] = (y_sel_min, y_unsel_max, delta_k_frob, 0)
StructuredBuffer<uint2>  g_kv_block_cnt   : register(t4);  // [b] = (token_count, selected_count)

// Problem #5 SRVs
StructuredBuffer<uint4>  g_sp_nodes       : register(t5);  // [tree*stride + v] = (parent, depth, flags, asuint(logprob))
StructuredBuffer<uint2>  g_sp_tree_meta   : register(t6);  // [tree] = (node_count, max_depth)

// Problem #6 SRVs
StructuredBuffer<float>  g_j2_y           : register(t7);  // [n] vertex score y_v
StructuredBuffer<float>  g_j2_reward      : register(t8);  // [n] linear reward r_v
StructuredBuffer<uint4>  g_j2_vmeta       : register(t9);  // [v] = (pos[v], in_mis[v], u_star[v], blk_count[v])
StructuredBuffer<uint>   g_j2_adj_off     : register(t10); // [n + 1] undirected CSR offsets
StructuredBuffer<uint>   g_j2_adj_nbr     : register(t11); // [2*|E|] undirected CSR neighbors
StructuredBuffer<uint>   g_j2_fwd_off     : register(t12); // [n + 1] forward-oriented DAG CSR offsets
StructuredBuffer<uint>   g_j2_fwd_nbr     : register(t13); // [|E|]   forward-oriented DAG CSR neighbors

// =========================================================================
// Read-Write Unordered Access Views (UAVs: u0..u6, strict cs_5_0 <= 8)
// =========================================================================
RWStructuredBuffer<float4> g_uav_f32x4_a  : register(u0); // P4: block_scan_out | P6: wall_grad_out
RWStructuredBuffer<float4> g_uav_f32x4_b  : register(u1); // P4: global_cert    | P5: unused
RWStructuredBuffer<uint>   g_uav_u32_a    : register(u2); // P4: block_decisions| P5: node_dec_out  | P6: wall_counter
RWStructuredBuffer<uint4>  g_uav_u32x4_a  : register(u3); // P5: tree_best_leaf | P6: tubular_walls (v, u*, asuint(d), bkt)
RWStructuredBuffer<uint2>  g_uav_u32x2_a  : register(u4); // P6: per-wall heap scratch (pos_key, node)
RWStructuredBuffer<uint4>  g_uav_u32x4_b  : register(u5); // P6: per-wall sparse table (node, cur_blk, in_heap, valid)

#define g_kv_block_scan   g_uav_f32x4_a
#define g_kv_global_cert  g_uav_f32x4_b
#define g_kv_decisions    g_uav_u32_a

#define g_sp_dec_out      g_uav_u32_a
#define g_sp_best_out     g_uav_u32x4_a

#define g_j2_wall_cnt     g_uav_u32_a
#define g_j2_walls_q      g_uav_u32x4_a
#define g_j2_wall_grad    g_uav_f32x4_a
#define g_j2_heap_buf     g_uav_u32x2_a
#define g_j2_ht_buf       g_uav_u32x4_b

static const float ZC_INF_F = 1e30f;

// =========================================================================
// KERNEL 1 (Problem #4, Pass 1): CS_KvCertBlockScan
// One 64-thread workgroup per KV block computes O(d) centroid projection
// c_b = s * <dq, mu_b> and Cauchy-Schwarz interval radius eta_b.
// =========================================================================
groupshared float gs_kv_dot[64];

[numthreads(64, 1, 1)]
void CS_KvCertBlockScan(
    uint3 gid  : SV_GroupID,
    uint3 gtid : SV_GroupThreadID) {
    uint b   = gid.x;
    uint tid = gtid.x;
    if (b >= kv_num_blocks) return;

    float partial = 0.0f;
    uint base = b * kv_dim;
    for (uint i = tid; i < kv_dim; i += 64u) {
        partial += g_kv_dq[i] * g_kv_centroids[base + i];
    }
    gs_kv_dot[tid] = partial;
    GroupMemoryBarrierWithGroupSync();

    [unroll]
    for (uint stride = 32u; stride > 0u; stride >>= 1u) {
        if (tid < stride) {
            gs_kv_dot[tid] += gs_kv_dot[tid + stride];
        }
        GroupMemoryBarrierWithGroupSync();
    }

    if (tid == 0u) {
        float4 geom  = g_kv_block_geom[b];
        float4 sc    = g_kv_block_score[b];
        uint2  cnt   = g_kv_block_cnt[b];

        float c_b     = kv_inv_sqrt_d * gs_kv_dot[0];
        float dk_inf  = max(0.0f, geom.w);
        float eta_raw = kv_inv_sqrt_d * (kv_norm_dq * geom.x + kv_norm_qp * dk_inf);
        float fp_pad  = 1e-5f * (1.0f + abs(c_b) + eta_raw + kv_inv_sqrt_d * kv_norm_qp * geom.z);
        float eta_b   = eta_raw + fp_pad;

        float lo_sel   = (cnt.y > 0u)     ? (sc.x + c_b - eta_b) :  ZC_INF_F;
        float hi_unsel = (cnt.y < cnt.x)  ? (sc.y + c_b + eta_b) : -ZC_INF_F;

        g_kv_block_scan[b] = float4(c_b, eta_b, lo_sel, hi_unsel);
    }
}

// =========================================================================
// KERNEL 2 (Problem #4, Pass 2): CS_KvCertGlobalDecide
// Reduces global L_{S*}, U_{\bar{S*}}, eps_inf, orthogonal Pythagoras B_2,
// and emits sound per-block skip decisions (0=RECOMP, 1=SKIP_OUT, 2=CERT_IN, 3=GLOBAL).
// =========================================================================
groupshared float gs_kv_lo[256];
groupshared float gs_kv_hi[256];
groupshared float gs_kv_minlo[256];
groupshared float gs_kv_maxhi[256];
groupshared float gs_kv_sumcb[256];
groupshared float gs_kv_b2sq[256];

[numthreads(256, 1, 1)]
void CS_KvCertGlobalDecide(uint3 gtid : SV_GroupThreadID) {
    uint tid = gtid.x;
    uint B   = kv_num_blocks;

    float t_lo    =  ZC_INF_F;
    float t_hi    = -ZC_INF_F;
    float t_minlo =  ZC_INF_F;
    float t_maxhi = -ZC_INF_F;
    float t_sumcb =  0.0f;

    for (uint b = tid; b < B; b += 256u) {
        float4 scan = g_kv_block_scan[b];
        uint2  cnt  = g_kv_block_cnt[b];
        float  c_b  = scan.x;
        float  eta  = scan.y;
        t_lo    = min(t_lo, scan.z);
        t_hi    = max(t_hi, scan.w);
        t_minlo = min(t_minlo, c_b - eta);
        t_maxhi = max(t_maxhi, c_b + eta);
        t_sumcb += (float)cnt.x * c_b;
    }

    gs_kv_lo[tid]    = t_lo;
    gs_kv_hi[tid]    = t_hi;
    gs_kv_minlo[tid] = t_minlo;
    gs_kv_maxhi[tid] = t_maxhi;
    gs_kv_sumcb[tid] = t_sumcb;
    GroupMemoryBarrierWithGroupSync();

    [unroll]
    for (uint s = 128u; s > 0u; s >>= 1u) {
        if (tid < s) {
            gs_kv_lo[tid]    = min(gs_kv_lo[tid],    gs_kv_lo[tid + s]);
            gs_kv_hi[tid]    = max(gs_kv_hi[tid],    gs_kv_hi[tid + s]);
            gs_kv_minlo[tid] = min(gs_kv_minlo[tid], gs_kv_minlo[tid + s]);
            gs_kv_maxhi[tid] = max(gs_kv_maxhi[tid], gs_kv_maxhi[tid + s]);
            gs_kv_sumcb[tid] = gs_kv_sumcb[tid] +    gs_kv_sumcb[tid + s];
        }
        GroupMemoryBarrierWithGroupSync();
    }

    float L_star  = gs_kv_lo[0];
    float U_bar   = gs_kv_hi[0];
    float eps_inf = 0.5f * (gs_kv_maxhi[0] - gs_kv_minlo[0]);
    float c_bar   = (kv_total_tokens > 0u) ? (gs_kv_sumcb[0] / (float)kv_total_tokens) : 0.0f;

    // Orthogonal Pythagoras l_2 bound around mean shift c_bar
    float s2_dq2 = (kv_inv_sqrt_d * kv_inv_sqrt_d) * (kv_norm_dq * kv_norm_dq);
    float t_b2sq = 0.0f;
    for (uint b2 = tid; b2 < B; b2 += 256u) {
        float4 scan = g_kv_block_scan[b2];
        float4 geom = g_kv_block_geom[b2];
        float4 sc   = g_kv_block_score[b2];
        uint2  cnt  = g_kv_block_cnt[b2];
        float  dc   = scan.x - c_bar;
        float  qsq  = (float)cnt.x * (dc * dc) + s2_dq2 * geom.y;
        float  qtm  = sqrt(max(0.0f, qsq));
        float  fk   = (sc.z > 0.0f) ? sc.z : (sqrt((float)cnt.x) * max(0.0f, geom.w));
        float  ktm  = kv_inv_sqrt_d * kv_norm_qp * fk;
        float  bl2  = qtm + ktm + 1e-5f * (1.0f + qtm + ktm);
        t_b2sq += bl2 * bl2;
    }
    gs_kv_b2sq[tid] = t_b2sq;
    GroupMemoryBarrierWithGroupSync();

    [unroll]
    for (uint s2 = 128u; s2 > 0u; s2 >>= 1u) {
        if (tid < s2) gs_kv_b2sq[tid] += gs_kv_b2sq[tid + s2];
        GroupMemoryBarrierWithGroupSync();
    }

    float b2_eff   = sqrt(max(0.0f, gs_kv_b2sq[0]));
    bool  dir_ok   = (L_star > U_bar);
    bool  linf_ok  = (kv_r_inf > 0.0f) && (eps_inf < kv_r_inf * (1.0f - 1e-5f));
    bool  l2_ok    = (kv_r_l2  > 0.0f) && (b2_eff  < kv_r_l2  * (1.0f - 1e-5f));
    bool  glob_ok  = dir_ok || linf_ok || l2_ok;

    if (tid == 0u) {
        uint flags = (glob_ok ? 1u : 0u) | (dir_ok ? 2u : 0u) | (linf_ok ? 4u : 0u) | (l2_ok ? 8u : 0u);
        g_kv_global_cert[0] = float4(L_star, U_bar, eps_inf, b2_eff);
        g_kv_global_cert[1] = float4((float)flags, kv_r_inf, kv_r_l2, c_bar);
    }

    for (uint b3 = tid; b3 < B; b3 += 256u) {
        float4 scan = g_kv_block_scan[b3];
        uint2  cnt  = g_kv_block_cnt[b3];
        uint dec = 0u;
        if (glob_ok) {
            dec = 3u;
        } else if (cnt.y == 0u && scan.w < L_star) {
            dec = 1u;
        } else if (cnt.y == cnt.x && scan.z > U_bar) {
            dec = 2u;
        }
        g_kv_decisions[b3] = dec;
    }
}

// =========================================================================
// KERNEL 3 (Problem #5): CS_SpecTreeFlatContract
// Batched warp-uniform 100% branchless T_2-monoid pointer-jumping contraction
// over fixed-VRAM flat speculative trees (up to 256 nodes/tree in shared mem).
// =========================================================================
groupshared uint  gs_sp_anc[2][256];
groupshared uint  gs_sp_fn[2][256];
groupshared uint  gs_sp_best_depth[256];
groupshared float gs_sp_best_lp[256];
groupshared uint  gs_sp_best_idx[256];

uint T2Compose(uint child_fn, uint anc_fn) {
    uint a0 = anc_fn & 1u;
    uint a1 = (anc_fn >> 1u) & 1u;
    uint h0 = (child_fn >> a0) & 1u;
    uint h1 = (child_fn >> a1) & 1u;
    return (h1 << 1u) | h0;
}

[numthreads(256, 1, 1)]
void CS_SpecTreeFlatContract(
    uint3 gid  : SV_GroupID,
    uint3 gtid : SV_GroupThreadID) {
    uint tree = gid.x;
    uint tid  = gtid.x;
    if (tree >= sp_num_trees) return;

    uint2 meta      = g_sp_tree_meta[tree];
    uint  N         = min(meta.x, min(sp_tree_stride, 256u));
    uint  max_depth = meta.y;
    uint  base      = tree * sp_tree_stride;

    uint  node_depth = 0u;
    float node_lp    = -ZC_INF_F;
    uint  anc0       = 0u;
    uint  fn0        = 2u; // Identity T_2 element (0b10)

    if (tid < N) {
        uint4 nd = g_sp_nodes[base + tid];
        uint parent = (tid == 0u) ? 0u : min(nd.x, N - 1u);
        node_depth  = nd.y;
        uint flags  = nd.z;
        node_lp     = asfloat(nd.w);

        uint acc   = flags & 1u;
        uint par   = (flags >> 2u) & 1u;
        uint f_acc = acc << 1u;
        uint f_z2  = (tid == 0u) ? 2u : (1u + par);
        anc0 = parent;
        fn0  = (sp_contract_mode != 0u) ? f_z2 : f_acc;
    }

    gs_sp_anc[0][tid] = anc0;
    gs_sp_fn[0][tid]  = fn0;
    GroupMemoryBarrierWithGroupSync();

    // Fixed 8-stage warp-uniform branchless contraction (covers depth up to 256!)
    uint cur = 0u;
    uint rounds = 0u;
    uint span = 1u;
    [unroll]
    for (uint r = 0u; r < 8u; ++r) {
        uint nxt = 1u - cur;
        uint a   = gs_sp_anc[cur][tid];
        uint fv  = gs_sp_fn[cur][tid];
        uint fa  = gs_sp_fn[cur][a];
        uint aa  = gs_sp_anc[cur][a];
        uint fh  = T2Compose(fv, fa);
        // Branchless: inactive rounds simply compose with identity at root 0!
        gs_sp_anc[nxt][tid] = aa;
        gs_sp_fn[nxt][tid]  = fh;
        GroupMemoryBarrierWithGroupSync();
        cur = nxt;
        if (span < max_depth) {
            span <<= 1u;
            rounds++;
        }
    }

    uint dec = (gs_sp_fn[cur][tid] >> (sp_root_val & 1u)) & 1u;
    if (tid < N) {
        g_sp_dec_out[base + tid] = dec;
    }

    // Parallel tree reduction to select deepest accepted speculative leaf
    bool alive = (tid < N) && (dec != 0u);
    gs_sp_best_depth[tid] = alive ? node_depth : 0u;
    gs_sp_best_lp[tid]    = alive ? node_lp    : -ZC_INF_F;
    gs_sp_best_idx[tid]   = alive ? tid        : 0u;
    GroupMemoryBarrierWithGroupSync();

    [unroll]
    for (uint s = 128u; s > 0u; s >>= 1u) {
        if (tid < s) {
            uint  da = gs_sp_best_depth[tid];
            uint  db = gs_sp_best_depth[tid + s];
            float la = gs_sp_best_lp[tid];
            float lb = gs_sp_best_lp[tid + s];
            uint  ia = gs_sp_best_idx[tid];
            uint  ib = gs_sp_best_idx[tid + s];
            bool take_b = (db > da) || (db == da && lb > la);
            gs_sp_best_depth[tid] = take_b ? db : da;
            gs_sp_best_lp[tid]    = take_b ? lb : la;
            gs_sp_best_idx[tid]   = take_b ? ib : ia;
        }
        GroupMemoryBarrierWithGroupSync();
    }

    if (tid == 0u) {
        g_sp_best_out[tree] = uint4(gs_sp_best_idx[0], gs_sp_best_depth[0],
                                    asuint(gs_sp_best_lp[0]), rounds);
    }
}

// =========================================================================
// KERNEL 4 (Problem #6, Pass 1): CS_J2TubularTopKExtract
// Parallel O(n/P) tubular-band filter: emits non-MIS vertices with
// d(v) = y_{u*(v)} - y_v <= c_band * tau into compact wall queue.
// =========================================================================
[numthreads(256, 1, 1)]
void CS_J2TubularTopKExtract(uint3 dtid : SV_DispatchThreadID) {
    uint v = dtid.x;
    if (v >= j2_num_verts) return;

    uint4 vm = g_j2_vmeta[v]; // (pos, in_mis, u_star, blk_count)
    if (vm.y != 0u || vm.z == 0xFFFFFFFFu) return;

    uint  u_star = vm.z;
    float d_v    = max(0.0f, g_j2_y[u_star] - g_j2_y[v]);
    float cutoff = j2_c_band * max(j2_tau, 1e-6f);
    if (d_v > cutoff) return;

    uint slot;
    InterlockedAdd(g_j2_wall_cnt[0], 1u, slot);
    if (slot < j2_top_k_cap) {
        uint bkt = min(255u, (uint)((d_v / max(cutoff, 1e-12f)) * 256.0f));
        g_j2_walls_q[slot] = uint4(v, u_star, asuint(d_v), bkt);
    }
}

// =========================================================================
// KERNEL 5 (Problem #6, Pass 2): CS_J2TubularDeltaCascade
// Output-sensitive exact multi-vertex delta-cascade per extracted tubular wall
// using a per-wall bounded open-addressed table + binary min-heap (zero O(n)
// per-thread memory, zero float atomics -> strictly zero gradient variance).
// =========================================================================
uint J2HashNode(uint x) {
    x ^= x >> 16u;
    x *= 0x7feb352du;
    x ^= x >> 15u;
    return x;
}

float J2EvalKernel(float d_v, float tau, float c_band, uint mode) {
    float x = d_v / tau;
    if (mode == 0u) return 0.5f * exp(-x) / tau;
    if (mode == 1u) {
        float norm = max(1e-7f, 1.0f - exp(-c_band));
        return 0.5f * exp(-x) / (tau * norm);
    }
    float ex     = exp(-x);
    float sech_x = (2.0f * ex) / (1.0f + ex * ex);
    float base   = 0.5f * (sech_x * sech_x) / tau;
    if (mode == 2u) return base;
    float e2c = exp(-2.0f * c_band);
    float tc  = max(1e-7f, (1.0f - e2c) / (1.0f + e2c));
    return base / tc;
}

// Insert or update a touched vertex in per-wall open-addressed hash table
// Returns slot index, or 0xFFFFFFFFu on scratch table overflow.
uint J2TouchVertex(uint ht_base, uint mask, uint node, int delta, out uint newly_queued) {
    newly_queued = 0u;
    uint h = J2HashNode(node) & mask;
    for (uint probe = 0u; probe <= mask; ++probe) {
        uint idx = ht_base + ((h + probe) & mask);
        uint4 entry = g_j2_ht_buf[idx]; // (node, cur_blk, in_heap, valid)
        if (entry.w == 0u) {
            uint base_blk = g_j2_vmeta[node].w;
            uint nb = (uint)((int)base_blk + delta);
            g_j2_ht_buf[idx] = uint4(node, nb, 1u, 1u);
            newly_queued = 1u;
            return idx;
        }
        if (entry.x == node) {
            entry.y = (uint)((int)entry.y + delta);
            if (entry.z == 0u) {
                entry.z = 1u;
                newly_queued = 1u;
            }
            g_j2_ht_buf[idx] = entry;
            return idx;
        }
    }
    return 0xFFFFFFFFu;
}

void J2HeapPush(uint heap_base, inout uint heap_sz, uint cap, uint pos_key, uint node) {
    if (heap_sz >= cap) return;
    uint i = heap_sz;
    heap_sz = heap_sz + 1u;
    for (uint guard = 0u; guard < 32u; ++guard) {
        if (i == 0u) break;
        uint p = (i - 1u) >> 1u;
        uint2 pe = g_j2_heap_buf[heap_base + p];
        if (pe.x <= pos_key) break;
        g_j2_heap_buf[heap_base + i] = pe;
        i = p;
    }
    g_j2_heap_buf[heap_base + i] = uint2(pos_key, node);
}

uint2 J2HeapPop(uint heap_base, inout uint heap_sz) {
    uint2 top = g_j2_heap_buf[heap_base];
    heap_sz = heap_sz - 1u;
    if (heap_sz > 0u) {
        uint2 last = g_j2_heap_buf[heap_base + heap_sz];
        uint i = 0u;
        for (uint guard = 0u; guard < 32u; ++guard) {
            uint l = (i << 1u) + 1u;
            if (l >= heap_sz) break;
            uint r = l + 1u;
            uint c = l;
            uint2 lc = g_j2_heap_buf[heap_base + l];
            if (r < heap_sz) {
                uint2 rc = g_j2_heap_buf[heap_base + r];
                if (rc.x < lc.x) { c = r; lc = rc; }
            }
            if (last.x <= lc.x) break;
            g_j2_heap_buf[heap_base + i] = lc;
            i = c;
        }
        g_j2_heap_buf[heap_base + i] = last;
    }
    return top;
}

[numthreads(64, 1, 1)]
void CS_J2TubularDeltaCascade(uint3 dtid : SV_DispatchThreadID) {
    uint wi = dtid.x;
    if (wi >= j2_num_walls) return;

    uint cap = max(j2_scratch_cap, 16u);
    uint mask = cap - 1u;
    uint ht_base   = wi * cap;
    uint heap_base = wi * cap;

    // Clear per-wall sparse hash slots
    for (uint ci = 0u; ci < cap; ++ci) {
        g_j2_ht_buf[ht_base + ci] = uint4(0u, 0u, 0u, 0u);
    }

    uint4 wq     = g_j2_walls_q[wi];
    uint  v      = wq.x;
    uint  u_star = wq.y;
    float d_v    = asfloat(wq.z);
    uint  p_u    = g_j2_vmeta[u_star].x;

    float delta_F  = g_j2_reward[v];
    uint  flips    = 1u;
    uint  heap_sz  = 0u;
    uint  overflow = 0u;

    // Seed heap with undirected neighbors x of v satisfying pos[x] >= p_u
    uint v_beg = g_j2_adj_off[v];
    uint v_end = g_j2_adj_off[v + 1u];
    for (uint e = v_beg; e < v_end; ++e) {
        uint x = g_j2_adj_nbr[e];
        if (x == v || x >= j2_num_verts) continue;
        uint px = g_j2_vmeta[x].x;
        if (px < p_u) continue;
        uint nq = 0u;
        uint slot = J2TouchVertex(ht_base, mask, x, 1, nq);
        if (slot == 0xFFFFFFFFu) { overflow = 1u; break; }
        if (nq != 0u) {
            if (heap_sz >= cap) { overflow = 1u; break; }
            J2HeapPush(heap_base, heap_sz, cap, px, x);
        }
    }

    // Pop affected vertices in strictly increasing priority order pos[w]
    while (heap_sz > 0u && overflow == 0u) {
        uint2 item = J2HeapPop(heap_base, heap_sz);
        uint  w    = item.y;

        // Fetch exact updated cur_blk[w]
        uint h = J2HashNode(w) & mask;
        uint cur_blk = 0u;
        for (uint pr = 0u; pr <= mask; ++pr) {
            uint4 ent = g_j2_ht_buf[ht_base + ((h + pr) & mask)];
            if (ent.w != 0u && ent.x == w) {
                cur_blk = ent.y;
                break;
            }
        }

        uint new_in = (cur_blk == 0u) ? 1u : 0u;
        uint old_in = g_j2_vmeta[w].y;
        if (new_in == old_in) continue;

        flips++;
        int delta_blk = (new_in != 0u) ? 1 : -1;
        delta_F += (new_in != 0u) ? g_j2_reward[w] : -g_j2_reward[w];

        // Propagate ONLY along forward-oriented edges (pos[x] > pos[w]), skipping v
        uint w_beg = g_j2_fwd_off[w];
        uint w_end = g_j2_fwd_off[w + 1u];
        for (uint e2 = w_beg; e2 < w_end; ++e2) {
            uint x = g_j2_fwd_nbr[e2];
            if (x == v) continue;
            uint nq2 = 0u;
            uint slot2 = J2TouchVertex(ht_base, mask, x, delta_blk, nq2);
            if (slot2 == 0xFFFFFFFFu) { overflow = 1u; break; }
            if (nq2 != 0u) {
                if (heap_sz >= cap) { overflow = 1u; break; }
                J2HeapPush(heap_base, heap_sz, cap, g_j2_vmeta[x].x, x);
            }
        }
    }

    float tau   = max(j2_tau, 1e-6f);
    float k_val = J2EvalKernel(d_v, tau, j2_c_band, j2_kernel_mode);
    float w_val = (overflow == 0u) ? (k_val * delta_F) : 0.0f;
    // Emit canonical per-wall result (host/reduce sums canonically -> 0 variance!)
    g_j2_wall_grad[wi] = float4(w_val, delta_F, (float)flips, (float)overflow);
}
