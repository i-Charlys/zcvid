// zcvid_problems_4_to_6.wgsl - WebGPU / wgpu Compute Shaders (WGSL)
// Idiomatic WGSL port of zcvid_problems_4_to_6.hlsl for Category 2 (Problems #4, #5, #6):
//
//   1. CS_KvCertBlockScan      @workgroup_size(64, 1, 1)  — Problem #4 O(d) centroid projection
//   2. CS_KvCertGlobalDecide   @workgroup_size(256, 1, 1) — Problem #4 XI.3 R_inf/R_2 + Top-k decide
//   3. CS_SpecTreeFlatContract @workgroup_size(256, 1, 1) — Problem #5 branchless T_2 contraction
//   4. CS_J2TubularTopKExtract @workgroup_size(256, 1, 1) — Problem #6 tubular-band wall filter
//   5. CS_J2TubularDeltaCascade @workgroup_size(64, 1, 1) — Problem #6 output-sensitive delta-cascade

struct ZcvidProb4To6Params {
    // --- Problem #4 ---
    kv_num_blocks    : u32,
    kv_dim           : u32,
    kv_total_tokens  : u32,
    kv_inv_sqrt_d    : f32,
    kv_norm_dq       : f32,
    kv_norm_qp       : f32,
    kv_r_inf         : f32,
    kv_r_l2          : f32,

    // --- Problem #5 ---
    sp_num_trees     : u32,
    sp_tree_stride   : u32,
    sp_contract_mode : u32,
    sp_root_val      : u32,

    // --- Problem #6 ---
    j2_num_verts     : u32,
    j2_top_k_cap     : u32,
    j2_tau           : f32,
    j2_c_band        : f32,
    j2_kernel_mode   : u32,
    j2_num_walls     : u32,
    j2_scratch_cap   : u32,
    j2_pad0          : u32,
};

@group(0) @binding(0) var<uniform> params : ZcvidProb4To6Params;

// --- Problem #4 Bindings ---
@group(1) @binding(0) var<storage, read>       g_kv_dq          : array<f32>;
@group(1) @binding(1) var<storage, read>       g_kv_centroids   : array<f32>;
@group(1) @binding(2) var<storage, read>       g_kv_block_geom  : array<vec4<f32>>;
@group(1) @binding(3) var<storage, read>       g_kv_block_score : array<vec4<f32>>;
@group(1) @binding(4) var<storage, read>       g_kv_block_cnt   : array<vec2<u32>>;
@group(1) @binding(5) var<storage, read_write> g_kv_block_scan  : array<vec4<f32>>;
@group(1) @binding(6) var<storage, read_write> g_kv_global_cert : array<vec4<f32>>;
@group(1) @binding(7) var<storage, read_write> g_kv_decisions   : array<u32>;

// --- Problem #5 Bindings ---
@group(2) @binding(0) var<storage, read>       g_sp_nodes       : array<vec4<u32>>;
@group(2) @binding(1) var<storage, read>       g_sp_tree_meta   : array<vec2<u32>>;
@group(2) @binding(2) var<storage, read_write> g_sp_dec_out     : array<u32>;
@group(2) @binding(3) var<storage, read_write> g_sp_best_out    : array<vec4<u32>>;

// --- Problem #6 Bindings ---
@group(3) @binding(0) var<storage, read>       g_j2_y           : array<f32>;
@group(3) @binding(1) var<storage, read>       g_j2_reward      : array<f32>;
@group(3) @binding(2) var<storage, read>       g_j2_vmeta       : array<vec4<u32>>;
@group(3) @binding(3) var<storage, read>       g_j2_adj_off     : array<u32>;
@group(3) @binding(4) var<storage, read>       g_j2_adj_nbr     : array<u32>;
@group(3) @binding(5) var<storage, read>       g_j2_fwd_off     : array<u32>;
@group(3) @binding(6) var<storage, read>       g_j2_fwd_nbr     : array<u32>;
@group(3) @binding(7) var<storage, read_write> g_j2_wall_cnt    : array<atomic<u32>>;
@group(3) @binding(8) var<storage, read_write> g_j2_walls_q     : array<vec4<u32>>;
@group(3) @binding(9) var<storage, read_write> g_j2_wall_grad   : array<vec4<f32>>;
@group(3) @binding(10) var<storage, read_write> g_j2_heap_buf   : array<vec2<u32>>;
@group(3) @binding(11) var<storage, read_write> g_j2_ht_buf     : array<vec4<u32>>;

const ZC_INF_F : f32 = 1e30;

// =========================================================================
// KERNEL 1 (Problem #4, Pass 1): CS_KvCertBlockScan
// =========================================================================
var<workgroup> gs_kv_dot : array<f32, 64>;

@compute @workgroup_size(64, 1, 1)
fn CS_KvCertBlockScan(
    @builtin(workgroup_id)        gid  : vec3<u32>,
    @builtin(local_invocation_id) gtid : vec3<u32>
) {
    let b   = gid.x;
    let tid = gtid.x;
    if (b >= params.kv_num_blocks) { return; }

    var partial : f32 = 0.0;
    let base = b * params.kv_dim;
    var i : u32 = tid;
    loop {
        if (i >= params.kv_dim) { break; }
        partial = partial + g_kv_dq[i] * g_kv_centroids[base + i];
        i = i + 64u;
    }
    gs_kv_dot[tid] = partial;
    workgroupBarrier();

    var stride : u32 = 32u;
    loop {
        if (stride == 0u) { break; }
        if (tid < stride) {
            gs_kv_dot[tid] = gs_kv_dot[tid] + gs_kv_dot[tid + stride];
        }
        stride = stride >> 1u;
        workgroupBarrier();
    }

    if (tid == 0u) {
        let geom    = g_kv_block_geom[b];
        let sc      = g_kv_block_score[b];
        let cnt     = g_kv_block_cnt[b];
        let c_b     = params.kv_inv_sqrt_d * gs_kv_dot[0];
        let dk_inf  = max(0.0, geom.w);
        let eta_raw = params.kv_inv_sqrt_d * (params.kv_norm_dq * geom.x + params.kv_norm_qp * dk_inf);
        let fp_pad  = 1e-5 * (1.0 + abs(c_b) + eta_raw + params.kv_inv_sqrt_d * params.kv_norm_qp * geom.z);
        let eta_b   = eta_raw + fp_pad;

        let lo_sel   = select(ZC_INF_F,  sc.x + c_b - eta_b, cnt.y > 0u);
        let hi_unsel = select(-ZC_INF_F, sc.y + c_b + eta_b, cnt.y < cnt.x);
        g_kv_block_scan[b] = vec4<f32>(c_b, eta_b, lo_sel, hi_unsel);
    }
}

// =========================================================================
// KERNEL 2 (Problem #4, Pass 2): CS_KvCertGlobalDecide
// =========================================================================
var<workgroup> gs_kv_lo    : array<f32, 256>;
var<workgroup> gs_kv_hi    : array<f32, 256>;
var<workgroup> gs_kv_minlo : array<f32, 256>;
var<workgroup> gs_kv_maxhi : array<f32, 256>;
var<workgroup> gs_kv_sumcb : array<f32, 256>;
var<workgroup> gs_kv_b2sq  : array<f32, 256>;

@compute @workgroup_size(256, 1, 1)
fn CS_KvCertGlobalDecide(@builtin(local_invocation_id) gtid : vec3<u32>) {
    let tid = gtid.x;
    let B   = params.kv_num_blocks;

    var t_lo    : f32 =  ZC_INF_F;
    var t_hi    : f32 = -ZC_INF_F;
    var t_minlo : f32 =  ZC_INF_F;
    var t_maxhi : f32 = -ZC_INF_F;
    var t_sumcb : f32 =  0.0;

    var b : u32 = tid;
    loop {
        if (b >= B) { break; }
        let scan = g_kv_block_scan[b];
        let cnt  = g_kv_block_cnt[b];
        t_lo    = min(t_lo, scan.z);
        t_hi    = max(t_hi, scan.w);
        t_minlo = min(t_minlo, scan.x - scan.y);
        t_maxhi = max(t_maxhi, scan.x + scan.y);
        t_sumcb = t_sumcb + f32(cnt.x) * scan.x;
        b = b + 256u;
    }

    gs_kv_lo[tid]    = t_lo;
    gs_kv_hi[tid]    = t_hi;
    gs_kv_minlo[tid] = t_minlo;
    gs_kv_maxhi[tid] = t_maxhi;
    gs_kv_sumcb[tid] = t_sumcb;
    workgroupBarrier();

    var s : u32 = 128u;
    loop {
        if (s == 0u) { break; }
        if (tid < s) {
            gs_kv_lo[tid]    = min(gs_kv_lo[tid],    gs_kv_lo[tid + s]);
            gs_kv_hi[tid]    = max(gs_kv_hi[tid],    gs_kv_hi[tid + s]);
            gs_kv_minlo[tid] = min(gs_kv_minlo[tid], gs_kv_minlo[tid + s]);
            gs_kv_maxhi[tid] = max(gs_kv_maxhi[tid], gs_kv_maxhi[tid + s]);
            gs_kv_sumcb[tid] = gs_kv_sumcb[tid] +    gs_kv_sumcb[tid + s];
        }
        s = s >> 1u;
        workgroupBarrier();
    }

    let L_star  = gs_kv_lo[0];
    let U_bar   = gs_kv_hi[0];
    let eps_inf = 0.5 * (gs_kv_maxhi[0] - gs_kv_minlo[0]);
    let c_bar   = select(0.0, gs_kv_sumcb[0] / f32(params.kv_total_tokens), params.kv_total_tokens > 0u);

    let s2_dq2 = (params.kv_inv_sqrt_d * params.kv_inv_sqrt_d) * (params.kv_norm_dq * params.kv_norm_dq);
    var t_b2sq : f32 = 0.0;
    var b2 : u32 = tid;
    loop {
        if (b2 >= B) { break; }
        let scan = g_kv_block_scan[b2];
        let geom = g_kv_block_geom[b2];
        let sc   = g_kv_block_score[b2];
        let cnt  = g_kv_block_cnt[b2];
        let dc   = scan.x - c_bar;
        let qsq  = f32(cnt.x) * (dc * dc) + s2_dq2 * geom.y;
        let qtm  = sqrt(max(0.0, qsq));
        let fk   = select(sqrt(f32(cnt.x)) * max(0.0, geom.w), sc.z, sc.z > 0.0);
        let ktm  = params.kv_inv_sqrt_d * params.kv_norm_qp * fk;
        let bl2  = qtm + ktm + 1e-5 * (1.0 + qtm + ktm);
        t_b2sq = t_b2sq + bl2 * bl2;
        b2 = b2 + 256u;
    }
    gs_kv_b2sq[tid] = t_b2sq;
    workgroupBarrier();

    var s2 : u32 = 128u;
    loop {
        if (s2 == 0u) { break; }
        if (tid < s2) { gs_kv_b2sq[tid] = gs_kv_b2sq[tid] + gs_kv_b2sq[tid + s2]; }
        s2 = s2 >> 1u;
        workgroupBarrier();
    }

    let b2_eff  = sqrt(max(0.0, gs_kv_b2sq[0]));
    let dir_ok  = (L_star > U_bar);
    let linf_ok = (params.kv_r_inf > 0.0) && (eps_inf < params.kv_r_inf * (1.0 - 1e-5));
    let l2_ok   = (params.kv_r_l2  > 0.0) && (b2_eff  < params.kv_r_l2  * (1.0 - 1e-5));
    let glob_ok = dir_ok || linf_ok || l2_ok;

    if (tid == 0u) {
        let flags : u32 = select(0u, 1u, glob_ok) | select(0u, 2u, dir_ok) |
                          select(0u, 4u, linf_ok) | select(0u, 8u, l2_ok);
        g_kv_global_cert[0] = vec4<f32>(L_star, U_bar, eps_inf, b2_eff);
        g_kv_global_cert[1] = vec4<f32>(f32(flags), params.kv_r_inf, params.kv_r_l2, c_bar);
    }

    var b3 : u32 = tid;
    loop {
        if (b3 >= B) { break; }
        let scan = g_kv_block_scan[b3];
        let cnt  = g_kv_block_cnt[b3];
        var dec : u32 = 0u;
        if (glob_ok) {
            dec = 3u;
        } else if (cnt.y == 0u && scan.w < L_star) {
            dec = 1u;
        } else if (cnt.y == cnt.x && scan.z > U_bar) {
            dec = 2u;
        }
        g_kv_decisions[b3] = dec;
        b3 = b3 + 256u;
    }
}

// =========================================================================
// KERNEL 3 (Problem #5): CS_SpecTreeFlatContract
// =========================================================================
var<workgroup> gs_sp_anc        : array<u32, 512>; // [0..256) ping, [256..512) pong
var<workgroup> gs_sp_fn         : array<u32, 512>;
var<workgroup> gs_sp_best_depth : array<u32, 256>;
var<workgroup> gs_sp_best_lp    : array<f32, 256>;
var<workgroup> gs_sp_best_idx   : array<u32, 256>;

fn t2_compose(child_fn : u32, anc_fn : u32) -> u32 {
    let a0 = anc_fn & 1u;
    let a1 = (anc_fn >> 1u) & 1u;
    let h0 = (child_fn >> a0) & 1u;
    let h1 = (child_fn >> a1) & 1u;
    return (h1 << 1u) | h0;
}

@compute @workgroup_size(256, 1, 1)
fn CS_SpecTreeFlatContract(
    @builtin(workgroup_id)        gid  : vec3<u32>,
    @builtin(local_invocation_id) gtid : vec3<u32>
) {
    let tree = gid.x;
    let tid  = gtid.x;
    if (tree >= params.sp_num_trees) { return; }

    let meta      = g_sp_tree_meta[tree];
    let N         = min(meta.x, min(params.sp_tree_stride, 256u));
    let max_depth = meta.y;
    let base      = tree * params.sp_tree_stride;

    var node_depth : u32 = 0u;
    var node_lp    : f32 = -ZC_INF_F;
    var anc0       : u32 = 0u;
    var fn0        : u32 = 2u;

    if (tid < N) {
        let nd     = g_sp_nodes[base + tid];
        let parent = select(min(nd.x, N - 1u), 0u, tid == 0u);
        node_depth = nd.y;
        let flags  = nd.z;
        node_lp    = bitcast<f32>(nd.w);

        let acc   = flags & 1u;
        let par   = (flags >> 2u) & 1u;
        let f_acc = acc << 1u;
        let f_z2  = select(1u + par, 2u, tid == 0u);
        anc0 = parent;
        fn0  = select(f_acc, f_z2, params.sp_contract_mode != 0u);
    }

    gs_sp_anc[tid] = anc0;
    gs_sp_fn[tid]  = fn0;
    workgroupBarrier();

    // 8 uniform branchless pointer-jumping rounds (uniform barriers -> valid WGSL)
    var cur : u32 = 0u;
    var rounds : u32 = 0u;
    var span : u32 = 1u;
    for (var r : u32 = 0u; r < 8u; r = r + 1u) {
        let nxt = 1u - cur;
        let c_off = cur * 256u;
        let n_off = nxt * 256u;
        let a  = gs_sp_anc[c_off + tid];
        let fv = gs_sp_fn[c_off + tid];
        let fa = gs_sp_fn[c_off + a];
        let aa = gs_sp_anc[c_off + a];
        gs_sp_anc[n_off + tid] = aa;
        gs_sp_fn[n_off + tid]  = t2_compose(fv, fa);
        workgroupBarrier();
        cur = nxt;
        if (span < max_depth) {
            span = span << 1u;
            rounds = rounds + 1u;
        }
    }

    let dec = (gs_sp_fn[cur * 256u + tid] >> (params.sp_root_val & 1u)) & 1u;
    if (tid < N) {
        g_sp_dec_out[base + tid] = dec;
    }

    let alive = (tid < N) && (dec != 0u);
    gs_sp_best_depth[tid] = select(0u, node_depth, alive);
    gs_sp_best_lp[tid]    = select(-ZC_INF_F, node_lp, alive);
    gs_sp_best_idx[tid]   = select(0u, tid, alive);
    workgroupBarrier();

    var s : u32 = 128u;
    loop {
        if (s == 0u) { break; }
        if (tid < s) {
            let da = gs_sp_best_depth[tid];
            let db = gs_sp_best_depth[tid + s];
            let la = gs_sp_best_lp[tid];
            let lb = gs_sp_best_lp[tid + s];
            let ia = gs_sp_best_idx[tid];
            let ib = gs_sp_best_idx[tid + s];
            let take_b = (db > da) || (db == da && lb > la);
            gs_sp_best_depth[tid] = select(da, db, take_b);
            gs_sp_best_lp[tid]    = select(la, lb, take_b);
            gs_sp_best_idx[tid]   = select(ia, ib, take_b);
        }
        s = s >> 1u;
        workgroupBarrier();
    }

    if (tid == 0u) {
        g_sp_best_out[tree] = vec4<u32>(gs_sp_best_idx[0], gs_sp_best_depth[0],
                                        bitcast<u32>(gs_sp_best_lp[0]), rounds);
    }
}

// =========================================================================
// KERNEL 4 (Problem #6, Pass 1): CS_J2TubularTopKExtract
// =========================================================================
@compute @workgroup_size(256, 1, 1)
fn CS_J2TubularTopKExtract(@builtin(global_invocation_id) dtid : vec3<u32>) {
    let v = dtid.x;
    if (v >= params.j2_num_verts) { return; }

    let vm = g_j2_vmeta[v];
    if (vm.y != 0u || vm.z == 0xFFFFFFFFu) { return; }

    let u_star = vm.z;
    let d_v    = max(0.0, g_j2_y[u_star] - g_j2_y[v]);
    let cutoff = params.j2_c_band * max(params.j2_tau, 1e-6);
    if (d_v > cutoff) { return; }

    let slot = atomicAdd(&g_j2_wall_cnt[0], 1u);
    if (slot < params.j2_top_k_cap) {
        let bkt = min(255u, u32((d_v / max(cutoff, 1e-12)) * 256.0));
        g_j2_walls_q[slot] = vec4<u32>(v, u_star, bitcast<u32>(d_v), bkt);
    }
}

// =========================================================================
// KERNEL 5 (Problem #6, Pass 2): CS_J2TubularDeltaCascade
// =========================================================================
fn j2_hash_node(x_in : u32) -> u32 {
    var x = x_in;
    x = x ^ (x >> 16u);
    x = x * 0x7feb352du;
    x = x ^ (x >> 15u);
    return x;
}

fn j2_eval_kernel(d_v : f32, tau : f32, c_band : f32, mode : u32) -> f32 {
    let x = d_v / tau;
    if (mode == 0u) { return 0.5 * exp(-x) / tau; }
    if (mode == 1u) {
        let norm = max(1e-7, 1.0 - exp(-c_band));
        return 0.5 * exp(-x) / (tau * norm);
    }
    let ex     = exp(-x);
    let sech_x = (2.0 * ex) / (1.0 + ex * ex);
    let base   = 0.5 * (sech_x * sech_x) / tau;
    if (mode == 2u) { return base; }
    let e2c = exp(-2.0 * c_band);
    let tc  = max(1e-7, (1.0 - e2c) / (1.0 + e2c));
    return base / tc;
}

// Returns vec2(slot_or_sentinel, newly_queued_flag)
fn j2_touch_vertex(ht_base : u32, mask : u32, node : u32, delta : i32) -> vec2<u32> {
    let h = j2_hash_node(node) & mask;
    var probe : u32 = 0u;
    loop {
        if (probe > mask) { break; }
        let idx = ht_base + ((h + probe) & mask);
        var entry = g_j2_ht_buf[idx];
        if (entry.w == 0u) {
            let base_blk = g_j2_vmeta[node].w;
            let nb = u32(i32(base_blk) + delta);
            g_j2_ht_buf[idx] = vec4<u32>(node, nb, 1u, 1u);
            return vec2<u32>(idx, 1u);
        }
        if (entry.x == node) {
            entry.y = u32(i32(entry.y) + delta);
            var nq : u32 = 0u;
            if (entry.z == 0u) {
                entry.z = 1u;
                nq = 1u;
            }
            g_j2_ht_buf[idx] = entry;
            return vec2<u32>(idx, nq);
        }
        probe = probe + 1u;
    }
    return vec2<u32>(0xFFFFFFFFu, 0u);
}

fn j2_heap_push(heap_base : u32, heap_sz_in : u32, cap : u32, pos_key : u32, node : u32) -> u32 {
    if (heap_sz_in >= cap) { return heap_sz_in; }
    var i = heap_sz_in;
    for (var guard : u32 = 0u; guard < 32u; guard = guard + 1u) {
        if (i == 0u) { break; }
        let p  = (i - 1u) >> 1u;
        let pe = g_j2_heap_buf[heap_base + p];
        if (pe.x <= pos_key) { break; }
        g_j2_heap_buf[heap_base + i] = pe;
        i = p;
    }
    g_j2_heap_buf[heap_base + i] = vec2<u32>(pos_key, node);
    return heap_sz_in + 1u;
}

fn j2_heap_pop(heap_base : u32, heap_sz_new : u32) -> vec2<u32> {
    let top = g_j2_heap_buf[heap_base];
    if (heap_sz_new > 0u) {
        let last = g_j2_heap_buf[heap_base + heap_sz_new];
        var i : u32 = 0u;
        for (var guard : u32 = 0u; guard < 32u; guard = guard + 1u) {
            let l = (i << 1u) + 1u;
            if (l >= heap_sz_new) { break; }
            let r = l + 1u;
            var c  = l;
            var lc = g_j2_heap_buf[heap_base + l];
            if (r < heap_sz_new) {
                let rc = g_j2_heap_buf[heap_base + r];
                if (rc.x < lc.x) { c = r; lc = rc; }
            }
            if (last.x <= lc.x) { break; }
            g_j2_heap_buf[heap_base + i] = lc;
            i = c;
        }
        g_j2_heap_buf[heap_base + i] = last;
    }
    return top;
}

@compute @workgroup_size(64, 1, 1)
fn CS_J2TubularDeltaCascade(@builtin(global_invocation_id) dtid : vec3<u32>) {
    let wi = dtid.x;
    if (wi >= params.j2_num_walls) { return; }

    let cap       = max(params.j2_scratch_cap, 16u);
    let mask      = cap - 1u;
    let ht_base   = wi * cap;
    let heap_base = wi * cap;

    for (var ci : u32 = 0u; ci < cap; ci = ci + 1u) {
        g_j2_ht_buf[ht_base + ci] = vec4<u32>(0u, 0u, 0u, 0u);
    }

    let wq     = g_j2_walls_q[wi];
    let v      = wq.x;
    let u_star = wq.y;
    let d_v    = bitcast<f32>(wq.z);
    let p_u    = g_j2_vmeta[u_star].x;

    var delta_F  : f32 = g_j2_reward[v];
    var flips    : u32 = 1u;
    var heap_sz  : u32 = 0u;
    var overflow : u32 = 0u;

    let v_beg = g_j2_adj_off[v];
    let v_end = g_j2_adj_off[v + 1u];
    for (var e : u32 = v_beg; e < v_end; e = e + 1u) {
        let x = g_j2_adj_nbr[e];
        if (x == v || x >= params.j2_num_verts) { continue; }
        let px = g_j2_vmeta[x].x;
        if (px < p_u) { continue; }
        let tr = j2_touch_vertex(ht_base, mask, x, 1);
        if (tr.x == 0xFFFFFFFFu) { overflow = 1u; break; }
        if (tr.y != 0u) {
            if (heap_sz >= cap) { overflow = 1u; break; }
            heap_sz = j2_heap_push(heap_base, heap_sz, cap, px, x);
        }
    }

    loop {
        if (heap_sz == 0u || overflow != 0u) { break; }
        heap_sz = heap_sz - 1u;
        let item = j2_heap_pop(heap_base, heap_sz);
        let w    = item.y;

        let h = j2_hash_node(w) & mask;
        var cur_blk : u32 = 0u;
        var pr : u32 = 0u;
        loop {
            if (pr > mask) { break; }
            let ent = g_j2_ht_buf[ht_base + ((h + pr) & mask)];
            if (ent.w != 0u && ent.x == w) {
                cur_blk = ent.y;
                break;
            }
            pr = pr + 1u;
        }

        let new_in = select(0u, 1u, cur_blk == 0u);
        let old_in = g_j2_vmeta[w].y;
        if (new_in == old_in) { continue; }

        flips = flips + 1u;
        let delta_blk : i32 = select(-1, 1, new_in != 0u);
        delta_F = delta_F + select(-g_j2_reward[w], g_j2_reward[w], new_in != 0u);

        let w_beg = g_j2_fwd_off[w];
        let w_end = g_j2_fwd_off[w + 1u];
        for (var e2 : u32 = w_beg; e2 < w_end; e2 = e2 + 1u) {
            let x = g_j2_fwd_nbr[e2];
            if (x == v) { continue; }
            let tr2 = j2_touch_vertex(ht_base, mask, x, delta_blk);
            if (tr2.x == 0xFFFFFFFFu) { overflow = 1u; break; }
            if (tr2.y != 0u) {
                if (heap_sz >= cap) { overflow = 1u; break; }
                heap_sz = j2_heap_push(heap_base, heap_sz, cap, g_j2_vmeta[x].x, x);
            }
        }
    }

    let tau   = max(params.j2_tau, 1e-6);
    let k_val = j2_eval_kernel(d_v, tau, params.j2_c_band, params.j2_kernel_mode);
    let w_val = select(0.0, k_val * delta_F, overflow == 0u);
    g_j2_wall_grad[wi] = vec4<f32>(w_val, delta_F, f32(flips), f32(overflow));
}
