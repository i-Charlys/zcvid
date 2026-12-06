/*
 * test_zcvid_shaders.c - Windows D3DCompile + D3D11 Compute Shader Compilation
 *                        and GPU-vs-CPU Parity Verification for R2 Shaders
 *                        (zcvid_problems_4_to_6.hlsl: Problems #4, #5, #6).
 */

#ifndef _WIN32
#include <stdio.h>
int main(void) {
    printf("test_zcvid_shaders skipped on non-Windows host.\n");
    return 0;
}
#else

#define COBJMACROS
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <d3d11.h>
#include <d3dcompiler.h>

#include <assert.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "zcvid_rdo_j2.h"
#include "zcmath_vendor/zcvid_kv_cert.h"

#ifndef ZCVID_SOURCE_DIR
#define ZCVID_SOURCE_DIR "."
#endif

typedef struct {
    uint32_t kv_num_blocks;
    uint32_t kv_dim;
    uint32_t kv_total_tokens;
    float    kv_inv_sqrt_d;
    float    kv_norm_dq;
    float    kv_norm_qp;
    float    kv_r_inf;
    float    kv_r_l2;

    uint32_t sp_num_trees;
    uint32_t sp_tree_stride;
    uint32_t sp_contract_mode;
    uint32_t sp_root_val;

    uint32_t j2_num_verts;
    uint32_t j2_top_k_cap;
    float    j2_tau;
    float    j2_c_band;
    uint32_t j2_kernel_mode;
    uint32_t j2_num_walls;
    uint32_t j2_scratch_cap;
    uint32_t j2_pad0;
} hlsl_params_t;

typedef struct { float x, y, z, w; } f4_t;
typedef struct { uint32_t x, y, z, w; } u4_t;
typedef struct { uint32_t x, y; } u2_t;

static uint32_t float_to_bits(float f) {
    uint32_t u = 0U;
    memcpy(&u, &f, sizeof(u));
    return u;
}

static float bits_to_float(uint32_t u) {
    float f = 0.0f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static ID3D11Buffer *create_cbuffer(ID3D11Device *dev, const void *data, UINT byte_width) {
    D3D11_BUFFER_DESC desc;
    memset(&desc, 0, sizeof(desc));
    desc.ByteWidth = byte_width;
    desc.Usage = D3D11_USAGE_DEFAULT;
    desc.BindFlags = D3D11_BIND_CONSTANT_BUFFER;

    D3D11_SUBRESOURCE_DATA init;
    memset(&init, 0, sizeof(init));
    init.pSysMem = data;

    ID3D11Buffer *buf = NULL;
    HRESULT hr = ID3D11Device_CreateBuffer(dev, &desc, data ? &init : NULL, &buf);
    assert(SUCCEEDED(hr) && buf != NULL);
    return buf;
}

static ID3D11Buffer *create_struct_srv(ID3D11Device *dev, const void *data,
                                       UINT elem_stride, UINT num_elems,
                                       ID3D11ShaderResourceView **out_srv) {
    if (num_elems == 0U) num_elems = 1U;
    D3D11_BUFFER_DESC desc;
    memset(&desc, 0, sizeof(desc));
    desc.ByteWidth = elem_stride * num_elems;
    desc.Usage = D3D11_USAGE_DEFAULT;
    desc.BindFlags = D3D11_BIND_SHADER_RESOURCE;
    desc.MiscFlags = D3D11_RESOURCE_MISC_BUFFER_STRUCTURED;
    desc.StructureByteStride = elem_stride;

    D3D11_SUBRESOURCE_DATA init;
    memset(&init, 0, sizeof(init));
    init.pSysMem = data;

    ID3D11Buffer *buf = NULL;
    HRESULT hr = ID3D11Device_CreateBuffer(dev, &desc, data ? &init : NULL, &buf);
    assert(SUCCEEDED(hr) && buf != NULL);

    D3D11_SHADER_RESOURCE_VIEW_DESC sdesc;
    memset(&sdesc, 0, sizeof(sdesc));
    sdesc.Format = DXGI_FORMAT_UNKNOWN;
    sdesc.ViewDimension = D3D11_SRV_DIMENSION_BUFFEREX;
    sdesc.BufferEx.FirstElement = 0;
    sdesc.BufferEx.NumElements = num_elems;

    hr = ID3D11Device_CreateShaderResourceView(dev, (ID3D11Resource *)buf, &sdesc, out_srv);
    assert(SUCCEEDED(hr) && *out_srv != NULL);
    return buf;
}

static ID3D11Buffer *create_struct_uav(ID3D11Device *dev, const void *init_data,
                                       UINT elem_stride, UINT num_elems,
                                       ID3D11UnorderedAccessView **out_uav) {
    if (num_elems == 0U) num_elems = 1U;
    D3D11_BUFFER_DESC desc;
    memset(&desc, 0, sizeof(desc));
    desc.ByteWidth = elem_stride * num_elems;
    desc.Usage = D3D11_USAGE_DEFAULT;
    desc.BindFlags = D3D11_BIND_UNORDERED_ACCESS | D3D11_BIND_SHADER_RESOURCE;
    desc.MiscFlags = D3D11_RESOURCE_MISC_BUFFER_STRUCTURED;
    desc.StructureByteStride = elem_stride;

    D3D11_SUBRESOURCE_DATA init;
    memset(&init, 0, sizeof(init));
    init.pSysMem = init_data;

    ID3D11Buffer *buf = NULL;
    HRESULT hr = ID3D11Device_CreateBuffer(dev, &desc, init_data ? &init : NULL, &buf);
    assert(SUCCEEDED(hr) && buf != NULL);

    D3D11_UNORDERED_ACCESS_VIEW_DESC udesc;
    memset(&udesc, 0, sizeof(udesc));
    udesc.Format = DXGI_FORMAT_UNKNOWN;
    udesc.ViewDimension = D3D11_UAV_DIMENSION_BUFFER;
    udesc.Buffer.FirstElement = 0;
    udesc.Buffer.NumElements = num_elems;

    hr = ID3D11Device_CreateUnorderedAccessView(dev, (ID3D11Resource *)buf, &udesc, out_uav);
    assert(SUCCEEDED(hr) && *out_uav != NULL);
    return buf;
}

static void readback_buffer(ID3D11Device *dev, ID3D11DeviceContext *ctx,
                            ID3D11Buffer *src, void *dst, UINT byte_width) {
    D3D11_BUFFER_DESC src_desc;
    ID3D11Buffer_GetDesc(src, &src_desc);

    D3D11_BUFFER_DESC desc;
    memset(&desc, 0, sizeof(desc));
    desc.ByteWidth = src_desc.ByteWidth;
    desc.Usage = D3D11_USAGE_STAGING;
    desc.CPUAccessFlags = D3D11_CPU_ACCESS_READ;

    ID3D11Buffer *stg = NULL;
    HRESULT hr = ID3D11Device_CreateBuffer(dev, &desc, NULL, &stg);
    assert(SUCCEEDED(hr) && stg != NULL);

    ID3D11DeviceContext_CopyResource(ctx, (ID3D11Resource *)stg, (ID3D11Resource *)src);

    D3D11_MAPPED_SUBRESOURCE map;
    memset(&map, 0, sizeof(map));
    hr = ID3D11DeviceContext_Map(ctx, (ID3D11Resource *)stg, 0, D3D11_MAP_READ, 0, &map);
    assert(SUCCEEDED(hr));
    UINT cp = (byte_width <= src_desc.ByteWidth) ? byte_width : src_desc.ByteWidth;
    memcpy(dst, map.pData, cp);
    ID3D11DeviceContext_Unmap(ctx, (ID3D11Resource *)stg, 0);
    ID3D11Buffer_Release(stg);
}

static void test_kv_cert_gpu_parity(ID3D11Device *dev, ID3D11DeviceContext *ctx,
                                     ID3D11ComputeShader *cs_scan,
                                     ID3D11ComputeShader *cs_decide) {
    enum { B = 8, TOK_PER_B = 4, NTOK = B * TOK_PER_B, DIM = 32, TOPK = 4 };
    double keys[NTOK * DIM];
    double q_base[DIM];
    double q_new[DIM];
    uint32_t starts[B + 1];
    for (uint32_t b = 0U; b <= B; ++b) starts[b] = b * TOK_PER_B;

    for (uint32_t i = 0U; i < NTOK; ++i) {
        uint32_t blk = i / TOK_PER_B;
        for (uint32_t d = 0U; d < DIM; ++d) {
            if (blk == 0U) {
                keys[i * DIM + d] = (d == 0U) ? (4.0 + 0.05 * (double)i) : 0.02 * (double)((i + d) & 3U);
            } else {
                keys[i * DIM + d] = (d == 1U) ? (-3.0 - 0.1 * (double)i) : 0.01 * (double)((i * 3U + d) & 7U);
            }
        }
    }
    for (uint32_t d = 0U; d < DIM; ++d) {
        q_base[d] = (d == 0U) ? 2.0 : ((d == 1U) ? 0.5 : 0.01);
        q_new[d]  = (d == 0U) ? 2.15 : ((d == 1U) ? 0.48 : 0.012);
    }

    size_t meta_sz = zc_kv_required_meta_bytes(B);
    size_t vec_sz  = zc_kv_required_vec_bytes(B, DIM);
    uint8_t *meta_arena = (uint8_t *)malloc(meta_sz);
    uint8_t *vec_arena  = (uint8_t *)malloc(vec_sz);
    assert(meta_arena && vec_arena);

    zc_kv_cache_t cache;
    bool built = zc_kv_cache_build(&cache, meta_arena, meta_sz, vec_arena, vec_sz,
                                   keys, q_base, NTOK, DIM, TOPK, B, starts, NULL,
                                   false, NULL, NULL);
    assert(built);

    uint8_t cpu_dec[B];
    zc_kv_cert_result_t cpu_res = zc_kv_certify_perturbation(&cache, q_new, NULL, NULL,
                                                             0.0, 0.0, false, cpu_dec, NULL, NULL);
    assert(cpu_res.chamber_preserved);

    float dq_f[DIM];
    double dq_norm2 = 0.0, qp_norm2 = 0.0;
    for (uint32_t d = 0U; d < DIM; ++d) {
        double dq = q_new[d] - q_base[d];
        dq_f[d] = (float)dq;
        dq_norm2 += dq * dq;
        qp_norm2 += q_new[d] * q_new[d];
    }

    float centroids_f[B * DIM];
    f4_t geom_f[B];
    f4_t score_f[B];
    u2_t cnt_u[B];
    for (uint32_t b = 0U; b < B; ++b) {
        zc_kv_block_meta_t m = zc_kv_load_meta(&cache, b);
        double mu_d[DIM];
        memcpy(mu_d, vec_arena + m.centroid_ref.off, DIM * sizeof(double));
        for (uint32_t d = 0U; d < DIM; ++d) centroids_f[b * DIM + d] = (float)mu_d[d];
        geom_f[b] = (f4_t){ (float)m.radius_key, (float)m.var_key, (float)m.max_key_norm, 0.0f };
        score_f[b] = (f4_t){
            (m.selected_count > 0U) ? (float)m.y_sel_min : 1e30f,
            (m.selected_count < m.token_count) ? (float)m.y_unsel_max : -1e30f,
            0.0f, 0.0f
        };
        cnt_u[b] = (u2_t){ m.token_count, m.selected_count };
    }

    hlsl_params_t params;
    memset(&params, 0, sizeof(params));
    params.kv_num_blocks = B;
    params.kv_dim = DIM;
    params.kv_total_tokens = NTOK;
    params.kv_inv_sqrt_d = (float)cache.inv_sqrt_d;
    params.kv_norm_dq = (float)sqrt(dq_norm2);
    params.kv_norm_qp = (float)sqrt(qp_norm2);
    params.kv_r_inf = (float)cache.r_inf_topk;
    params.kv_r_l2 = (float)cache.r_l2_topk;

    ID3D11Buffer *cb = create_cbuffer(dev, &params, sizeof(params));
    ID3D11ShaderResourceView *srv[5] = {NULL};
    ID3D11Buffer *sb[5] = {NULL};
    sb[0] = create_struct_srv(dev, dq_f, sizeof(float), DIM, &srv[0]);
    sb[1] = create_struct_srv(dev, centroids_f, sizeof(float), B * DIM, &srv[1]);
    sb[2] = create_struct_srv(dev, geom_f, sizeof(f4_t), B, &srv[2]);
    sb[3] = create_struct_srv(dev, score_f, sizeof(f4_t), B, &srv[3]);
    sb[4] = create_struct_srv(dev, cnt_u, sizeof(u2_t), B, &srv[4]);

    ID3D11UnorderedAccessView *uav[3] = {NULL};
    ID3D11Buffer *ub[3] = {NULL};
    ub[0] = create_struct_uav(dev, NULL, sizeof(f4_t), B, &uav[0]);
    ub[1] = create_struct_uav(dev, NULL, sizeof(f4_t), 2U, &uav[1]);
    ub[2] = create_struct_uav(dev, NULL, sizeof(uint32_t), B, &uav[2]);

    ID3D11DeviceContext_CSSetConstantBuffers(ctx, 0, 1, &cb);
    ID3D11DeviceContext_CSSetShaderResources(ctx, 0, 5, srv);
    ID3D11DeviceContext_CSSetUnorderedAccessViews(ctx, 0, 3, uav, NULL);
    ID3D11DeviceContext_CSSetShader(ctx, cs_scan, NULL, 0);
    ID3D11DeviceContext_Dispatch(ctx, B, 1, 1);

    ID3D11DeviceContext_CSSetShader(ctx, cs_decide, NULL, 0);
    ID3D11DeviceContext_Dispatch(ctx, 1, 1, 1);

    ID3D11UnorderedAccessView *null_uav[3] = {NULL, NULL, NULL};
    ID3D11ShaderResourceView *null_srv[5] = {NULL, NULL, NULL, NULL, NULL};
    ID3D11DeviceContext_CSSetUnorderedAccessViews(ctx, 0, 3, null_uav, NULL);
    ID3D11DeviceContext_CSSetShaderResources(ctx, 0, 5, null_srv);
    ID3D11DeviceContext_CSSetShader(ctx, NULL, NULL, 0);

    f4_t gpu_global[2];
    uint32_t gpu_dec[B];
    readback_buffer(dev, ctx, ub[1], gpu_global, sizeof(gpu_global));
    readback_buffer(dev, ctx, ub[2], gpu_dec, sizeof(gpu_dec));

    uint32_t gflags = (uint32_t)lroundf(gpu_global[1].x);
    assert((gflags & 1U) != 0U);
    for (uint32_t b = 0U; b < B; ++b) {
        assert(gpu_dec[b] == (uint32_t)cpu_dec[b]);
    }

    for (int i = 0; i < 3; ++i) { ID3D11UnorderedAccessView_Release(uav[i]); ID3D11Buffer_Release(ub[i]); }
    for (int i = 0; i < 5; ++i) { ID3D11ShaderResourceView_Release(srv[i]); ID3D11Buffer_Release(sb[i]); }
    ID3D11Buffer_Release(cb);
    free(meta_arena);
    free(vec_arena);
    printf("  [PASS] D3D11 GPU parity: CS_KvCertBlockScan + CS_KvCertGlobalDecide (%u/%u blocks matched)\n", B, B);
}

static void test_spec_tree_gpu_parity(ID3D11Device *dev, ID3D11DeviceContext *ctx,
                                       ID3D11ComputeShader *cs_spec) {
    enum { NUM_TREES = 4, STRIDE = 64 };
    u4_t *gpu_nodes = (u4_t *)calloc((size_t)NUM_TREES * STRIDE, sizeof(u4_t));
    u2_t *gpu_meta  = (u2_t *)calloc(NUM_TREES, sizeof(u2_t));
    uint32_t *cpu_dec_all = (uint32_t *)calloc((size_t)NUM_TREES * STRIDE, sizeof(uint32_t));
    u4_t *cpu_best_all = (u4_t *)calloc(NUM_TREES, sizeof(u4_t));
    assert(gpu_nodes && gpu_meta && cpu_dec_all && cpu_best_all);

    for (uint32_t contract_mode = 0U; contract_mode <= 1U; ++contract_mode) {
        for (uint32_t t = 0U; t < NUM_TREES; ++t) {
            /* Root + 15 branching nodes = 16 nodes per tree (flags bit 0: accept, bit 2: Z2 preserve) */
            uint32_t ncnt = 1U;
            uint32_t max_d = 0U;
            gpu_nodes[(size_t)t * STRIDE + 0U] = (u4_t){ 0U, 0U, 1U | 4U, float_to_bits(0.0f) };
            for (uint32_t p = 0U; p < 5U; ++p) {
                for (uint32_t c = 0U; c < 3U; ++c) {
                    uint32_t depth = gpu_nodes[(size_t)t * STRIDE + p].y + 1U;
                    if (depth > max_d) max_d = depth;
                    uint32_t acc  = (((p + c + t) % 4U) != 3U) ? 1U : 0U;
                    uint32_t z2_p = (((p * 3U + c + t) & 1U) == 0U) ? 1U : 0U;
                    uint32_t flags = acc | (z2_p << 2);
                    float lp = -0.1f * (float)(p + c + 1U) + 0.01f * (float)t;
                    gpu_nodes[(size_t)t * STRIDE + ncnt] = (u4_t){ p, depth, flags, float_to_bits(lp) };
                    ncnt++;
                }
            }
            gpu_meta[t] = (u2_t){ ncnt, max_d };

            /* Exact sequential CPU oracle matching T2 contraction */
            uint32_t best_leaf = 0U;
            uint32_t best_depth = 0U;
            float best_lp = -1e30f;
            for (uint32_t v = 0U; v < ncnt; ++v) {
                u4_t nd = gpu_nodes[(size_t)t * STRIDE + v];
                uint32_t dec = 1U;
                if (v > 0U) {
                    uint32_t pdec = cpu_dec_all[(size_t)t * STRIDE + nd.x];
                    if (contract_mode == 0U) {
                        dec = (nd.z & 1U) ? pdec : 0U;
                    } else {
                        uint32_t par = (nd.z >> 2) & 1U;
                        dec = (par != 0U) ? pdec : (pdec ^ 1U);
                    }
                }
                cpu_dec_all[(size_t)t * STRIDE + v] = dec;
                if (dec != 0U) {
                    float lp = bits_to_float(nd.w);
                    if (v == 0U || nd.y > best_depth || (nd.y == best_depth && lp > best_lp)) {
                        best_leaf = v;
                        best_depth = nd.y;
                        best_lp = lp;
                    }
                }
            }
            cpu_best_all[t] = (u4_t){ best_leaf, best_depth, float_to_bits(best_lp), 0U };
        }

        hlsl_params_t params;
        memset(&params, 0, sizeof(params));
        params.sp_num_trees = NUM_TREES;
        params.sp_tree_stride = STRIDE;
        params.sp_contract_mode = contract_mode;
        params.sp_root_val = 1U;

        ID3D11Buffer *cb = create_cbuffer(dev, &params, sizeof(params));
        ID3D11ShaderResourceView *srv5 = NULL, *srv6 = NULL;
        ID3D11Buffer *sb5 = create_struct_srv(dev, gpu_nodes, sizeof(u4_t), NUM_TREES * STRIDE, &srv5);
        ID3D11Buffer *sb6 = create_struct_srv(dev, gpu_meta, sizeof(u2_t), NUM_TREES, &srv6);

        ID3D11UnorderedAccessView *uav2 = NULL, *uav3 = NULL;
        ID3D11Buffer *ub2 = create_struct_uav(dev, NULL, sizeof(uint32_t), NUM_TREES * STRIDE, &uav2);
        ID3D11Buffer *ub3 = create_struct_uav(dev, NULL, sizeof(u4_t), NUM_TREES, &uav3);

        ID3D11DeviceContext_CSSetConstantBuffers(ctx, 0, 1, &cb);
        ID3D11DeviceContext_CSSetShaderResources(ctx, 5, 1, &srv5);
        ID3D11DeviceContext_CSSetShaderResources(ctx, 6, 1, &srv6);
        ID3D11DeviceContext_CSSetUnorderedAccessViews(ctx, 2, 1, &uav2, NULL);
        ID3D11DeviceContext_CSSetUnorderedAccessViews(ctx, 3, 1, &uav3, NULL);
        ID3D11DeviceContext_CSSetShader(ctx, cs_spec, NULL, 0);
        ID3D11DeviceContext_Dispatch(ctx, NUM_TREES, 1, 1);

        ID3D11UnorderedAccessView *null_uav = NULL;
        ID3D11ShaderResourceView *null_srv = NULL;
        ID3D11DeviceContext_CSSetUnorderedAccessViews(ctx, 2, 1, &null_uav, NULL);
        ID3D11DeviceContext_CSSetUnorderedAccessViews(ctx, 3, 1, &null_uav, NULL);
        ID3D11DeviceContext_CSSetShaderResources(ctx, 5, 1, &null_srv);
        ID3D11DeviceContext_CSSetShaderResources(ctx, 6, 1, &null_srv);
        ID3D11DeviceContext_CSSetShader(ctx, NULL, NULL, 0);

        uint32_t gpu_dec[NUM_TREES * STRIDE];
        u4_t gpu_best[NUM_TREES];
        readback_buffer(dev, ctx, ub2, gpu_dec, sizeof(gpu_dec));
        readback_buffer(dev, ctx, ub3, gpu_best, sizeof(gpu_best));

        for (uint32_t t = 0U; t < NUM_TREES; ++t) {
            uint32_t ncnt = gpu_meta[t].x;
            for (uint32_t v = 0U; v < ncnt; ++v) {
                assert(gpu_dec[t * STRIDE + v] == cpu_dec_all[t * STRIDE + v]);
            }
            assert(gpu_best[t].x == cpu_best_all[t].x);
            assert(gpu_best[t].y == cpu_best_all[t].y);
            assert(fabsf(bits_to_float(gpu_best[t].z) - bits_to_float(cpu_best_all[t].z)) < 1e-5f);
        }

        ID3D11UnorderedAccessView_Release(uav2); ID3D11Buffer_Release(ub2);
        ID3D11UnorderedAccessView_Release(uav3); ID3D11Buffer_Release(ub3);
        ID3D11ShaderResourceView_Release(srv5); ID3D11Buffer_Release(sb5);
        ID3D11ShaderResourceView_Release(srv6); ID3D11Buffer_Release(sb6);
        ID3D11Buffer_Release(cb);
    }

    free(cpu_best_all);
    free(cpu_dec_all);
    free(gpu_meta);
    free(gpu_nodes);
    printf("  [PASS] D3D11 GPU parity: CS_SpecTreeFlatContract (modes 0 & 1 bit-exact)\n");
}

static void test_j2_tubular_gpu_parity(ID3D11Device *dev, ID3D11DeviceContext *ctx,
                                       ID3D11ComputeShader *cs_topk,
                                       ID3D11ComputeShader *cs_cascade) {
    enum { W_G = 8, H_G = 8, N = W_G * H_G, E_CAP = N * 4, TOPK_CAP = N, SCRATCH_CAP = 128 };
    uint32_t adj_off[N + 1];
    uint32_t adj_nbr[E_CAP];
    size_t num_directed = 0U;
    assert(zcvid_rdo_j2_build_grid_csr(W_G, H_G, adj_off, adj_nbr, E_CAP, &num_directed));
    assert(num_directed > 0U);
    size_t num_undir = num_directed >> 1;

    double y_d[N], rew_d[N], grad_cpu[N];
    float  y_f[N], rew_f[N];
    uint8_t in_mis[N];
    zc_j2_wall_t walls_cpu[N];
    for (uint32_t i = 0U; i < N; ++i) {
        y_f[i]   = 1.0f + 0.15f * sinf(0.41f * (float)i) + 0.002f * (float)(N - i);
        rew_f[i] = 1.0f + 0.05f * cosf(0.29f * (float)i);
        y_d[i]   = (double)y_f[i];
        rew_d[i] = (double)rew_f[i];
    }

    const float tau_f = 0.08f;
    const float c_band_f = 6.0f;
    zc_j2_workspace_t ws;
    memset(&ws, 0, sizeof(ws));
    assert(zc_j2_workspace_ensure(&ws, N, num_undir));

    zc_j2_fast_res_t cpu_res = zc_j2_tubular_fast_grad_ws(
        y_d, rew_d, adj_off, adj_nbr, N,
        (double)tau_f, (double)c_band_f, (size_t)TOPK_CAP,
        ZC_J2_KERNEL_LAPLACE_RAW, &ws, in_mis, grad_cpu, walls_cpu, N);
    assert(cpu_res.extracted_walls > 0U);

    u4_t vmeta[N];
    for (uint32_t v = 0U; v < N; ++v) {
        vmeta[v] = (u4_t){ ws.pos[v], (uint32_t)in_mis[v], ws.u_star[v], ws.blk_count[v] };
    }

    hlsl_params_t params;
    memset(&params, 0, sizeof(params));
    params.j2_num_verts = N;
    params.j2_top_k_cap = TOPK_CAP;
    params.j2_tau = tau_f;
    params.j2_c_band = c_band_f;
    params.j2_kernel_mode = 0U;
    params.j2_num_walls = 0U;
    params.j2_scratch_cap = SCRATCH_CAP;

    ID3D11ShaderResourceView *srv[7] = {NULL};
    ID3D11Buffer *sb[7] = {NULL};
    sb[0] = create_struct_srv(dev, y_f, sizeof(float), N, &srv[0]);              /* t7 */
    sb[1] = create_struct_srv(dev, rew_f, sizeof(float), N, &srv[1]);            /* t8 */
    sb[2] = create_struct_srv(dev, vmeta, sizeof(u4_t), N, &srv[2]);             /* t9 */
    sb[3] = create_struct_srv(dev, adj_off, sizeof(uint32_t), N + 1U, &srv[3]);  /* t10 */
    sb[4] = create_struct_srv(dev, adj_nbr, sizeof(uint32_t), (UINT)num_directed, &srv[4]); /* t11 */
    sb[5] = create_struct_srv(dev, ws.fwd_off, sizeof(uint32_t), N + 1U, &srv[5]); /* t12 */
    sb[6] = create_struct_srv(dev, ws.fwd_nbr, sizeof(uint32_t), (UINT)num_undir, &srv[6]); /* t13 */

    uint32_t zero_cnt = 0U;
    ID3D11UnorderedAccessView *uav[6] = {NULL};
    ID3D11Buffer *ub[6] = {NULL};
    ub[0] = create_struct_uav(dev, NULL, sizeof(f4_t), TOPK_CAP, &uav[0]); /* u0 */
    ub[1] = NULL; uav[1] = NULL;
    ub[2] = create_struct_uav(dev, &zero_cnt, sizeof(uint32_t), 1U, &uav[2]); /* u2 */
    ub[3] = create_struct_uav(dev, NULL, sizeof(u4_t), TOPK_CAP, &uav[3]); /* u3 */
    ub[4] = create_struct_uav(dev, NULL, sizeof(u2_t), TOPK_CAP * SCRATCH_CAP, &uav[4]); /* u4 */
    ub[5] = create_struct_uav(dev, NULL, sizeof(u4_t), TOPK_CAP * SCRATCH_CAP, &uav[5]); /* u5 */

    ID3D11Buffer *cb = create_cbuffer(dev, &params, sizeof(params));
    ID3D11DeviceContext_CSSetConstantBuffers(ctx, 0, 1, &cb);
    ID3D11DeviceContext_CSSetShaderResources(ctx, 7, 7, srv);
    ID3D11DeviceContext_CSSetUnorderedAccessViews(ctx, 2, 1, &uav[2], NULL);
    ID3D11DeviceContext_CSSetUnorderedAccessViews(ctx, 3, 1, &uav[3], NULL);
    ID3D11DeviceContext_CSSetShader(ctx, cs_topk, NULL, 0);
    ID3D11DeviceContext_Dispatch(ctx, (N + 255U) / 256U, 1, 1);

    ID3D11UnorderedAccessView *null_uav2[2] = {NULL, NULL};
    ID3D11DeviceContext_CSSetUnorderedAccessViews(ctx, 2, 2, null_uav2, NULL);

    uint32_t gpu_wall_cnt = 0U;
    readback_buffer(dev, ctx, ub[2], &gpu_wall_cnt, sizeof(gpu_wall_cnt));
    assert(gpu_wall_cnt == (uint32_t)cpu_res.extracted_walls);

    u4_t gpu_walls[TOPK_CAP];
    readback_buffer(dev, ctx, ub[3], gpu_walls, gpu_wall_cnt * (uint32_t)sizeof(u4_t));

    ID3D11Buffer_Release(cb);
    params.j2_num_walls = gpu_wall_cnt;
    cb = create_cbuffer(dev, &params, sizeof(params));
    ID3D11DeviceContext_CSSetConstantBuffers(ctx, 0, 1, &cb);
    ID3D11DeviceContext_CSSetShaderResources(ctx, 7, 7, srv);
    ID3D11DeviceContext_CSSetUnorderedAccessViews(ctx, 0, 1, &uav[0], NULL);
    ID3D11DeviceContext_CSSetUnorderedAccessViews(ctx, 3, 1, &uav[3], NULL);
    ID3D11DeviceContext_CSSetUnorderedAccessViews(ctx, 4, 1, &uav[4], NULL);
    ID3D11DeviceContext_CSSetUnorderedAccessViews(ctx, 5, 1, &uav[5], NULL);
    ID3D11DeviceContext_CSSetShader(ctx, cs_cascade, NULL, 0);
    ID3D11DeviceContext_Dispatch(ctx, (gpu_wall_cnt + 63U) / 64U, 1, 1);

    ID3D11UnorderedAccessView *null_uav6[6] = {NULL, NULL, NULL, NULL, NULL, NULL};
    ID3D11ShaderResourceView *null_srv7[7] = {NULL, NULL, NULL, NULL, NULL, NULL, NULL};
    ID3D11DeviceContext_CSSetUnorderedAccessViews(ctx, 0, 6, null_uav6, NULL);
    ID3D11DeviceContext_CSSetShaderResources(ctx, 7, 7, null_srv7);
    ID3D11DeviceContext_CSSetShader(ctx, NULL, NULL, 0);

    f4_t gpu_wgrad[TOPK_CAP];
    readback_buffer(dev, ctx, ub[0], gpu_wgrad, gpu_wall_cnt * (uint32_t)sizeof(f4_t));

    double grad_gpu_from_walls[N];
    memset(grad_gpu_from_walls, 0, sizeof(grad_gpu_from_walls));
    for (uint32_t wi = 0U; wi < gpu_wall_cnt; ++wi) {
        uint32_t v = gpu_walls[wi].x;
        uint32_t u = gpu_walls[wi].y;
        float dv = bits_to_float(gpu_walls[wi].z);
        assert(v < N && u < N);
        assert(gpu_wgrad[wi].w == 0.0f); /* zero scratch overflow */

        /* Find matching CPU wall for parity check */
        bool found = false;
        for (size_t cj = 0U; cj < cpu_res.extracted_walls; ++cj) {
            if (walls_cpu[cj].v == v) {
                found = true;
                assert(walls_cpu[cj].u_star == u);
                assert(fabs((double)dv - walls_cpu[cj].margin) < 1e-5);
                assert(fabs((double)gpu_wgrad[wi].y - walls_cpu[cj].jump_f) < 1e-4);
                assert((uint32_t)lroundf(gpu_wgrad[wi].z) == walls_cpu[cj].cascade_flips);
                assert(fabs((double)gpu_wgrad[wi].x - walls_cpu[cj].weight) < 1e-3);
                break;
            }
        }
        assert(found);
        grad_gpu_from_walls[v] += (double)gpu_wgrad[wi].x;
        grad_gpu_from_walls[u] -= (double)gpu_wgrad[wi].x;
    }

    double max_g_diff = 0.0;
    for (uint32_t i = 0U; i < N; ++i) {
        double df = fabs(grad_gpu_from_walls[i] - grad_cpu[i]);
        if (df > max_g_diff) max_g_diff = df;
    }
    assert(max_g_diff < 1e-3);

    for (int i = 0; i < 6; ++i) {
        if (uav[i]) ID3D11UnorderedAccessView_Release(uav[i]);
        if (ub[i])  ID3D11Buffer_Release(ub[i]);
    }
    for (int i = 0; i < 7; ++i) {
        ID3D11ShaderResourceView_Release(srv[i]);
        ID3D11Buffer_Release(sb[i]);
    }
    ID3D11Buffer_Release(cb);
    zc_j2_workspace_free(&ws);
    printf("  [PASS] D3D11 GPU parity: CS_J2TubularTopKExtract + CS_J2TubularDeltaCascade (walls=%u, max_grad_diff=%.2e)\n",
           gpu_wall_cnt, max_g_diff);
}

static ID3DBlob *compile_hlsl_cs(const wchar_t *path, const char *entry) {
    ID3DBlob *blob = NULL;
    ID3DBlob *err  = NULL;
    HRESULT hr = D3DCompileFromFile(path, NULL, D3D_COMPILE_STANDARD_FILE_INCLUDE,
                                    entry, "cs_5_0", D3DCOMPILE_OPTIMIZATION_LEVEL3,
                                    0, &blob, &err);
    if (FAILED(hr) || !blob) {
        fprintf(stderr, "HLSL compile FAILED for entry %s (hr=0x%08lx): %s\n",
                entry, (unsigned long)hr,
                err ? (const char *)ID3D10Blob_GetBufferPointer(err) : "<no message>");
        if (err) ID3D10Blob_Release(err);
        if (blob) ID3D10Blob_Release(blob);
        return NULL;
    }
    if (err) ID3D10Blob_Release(err);
    return blob;
}

int main(void) {
    char hlsl_utf8[1024];
    snprintf(hlsl_utf8, sizeof(hlsl_utf8), "%s/shaders/zcvid_problems_4_to_6.hlsl", ZCVID_SOURCE_DIR);
    wchar_t hlsl_wide[1024];
    int wlen = MultiByteToWideChar(CP_UTF8, 0, hlsl_utf8, -1, hlsl_wide, 1024);
    assert(wlen > 0);

    static const char *const k_entries[5] = {
        "CS_KvCertBlockScan",
        "CS_KvCertGlobalDecide",
        "CS_SpecTreeFlatContract",
        "CS_J2TubularTopKExtract",
        "CS_J2TubularDeltaCascade"
    };
    ID3DBlob *blobs[5] = {NULL};
    for (int i = 0; i < 5; ++i) {
        blobs[i] = compile_hlsl_cs(hlsl_wide, k_entries[i]);
        assert(blobs[i] != NULL);
        printf("  [PASS] D3DCompile cs_5_0: %s (%zu bytes bytecode)\n",
               k_entries[i], (size_t)ID3D10Blob_GetBufferSize(blobs[i]));
    }

    ID3D11Device *dev = NULL;
    ID3D11DeviceContext *ctx = NULL;
    D3D_FEATURE_LEVEL fl = D3D_FEATURE_LEVEL_11_0;
    D3D_FEATURE_LEVEL out_fl = D3D_FEATURE_LEVEL_11_0;
    HRESULT hr = D3D11CreateDevice(NULL, D3D_DRIVER_TYPE_HARDWARE, NULL, 0,
                                   &fl, 1, D3D11_SDK_VERSION, &dev, &out_fl, &ctx);
    const char *driver_name = "HARDWARE";
    if (FAILED(hr) || !dev) {
        hr = D3D11CreateDevice(NULL, D3D_DRIVER_TYPE_WARP, NULL, 0,
                               &fl, 1, D3D11_SDK_VERSION, &dev, &out_fl, &ctx);
        driver_name = "WARP";
    }
    if (FAILED(hr) || !dev || !ctx) {
        printf("  [WARN] No D3D11 hardware/WARP adapter available (hr=0x%08lx); compile check passed.\n",
               (unsigned long)hr);
        for (int i = 0; i < 5; ++i) ID3D10Blob_Release(blobs[i]);
        return 0;
    }
    printf("  [INFO] D3D11 compute runtime initialized (%s, FL=0x%x)\n", driver_name, (unsigned)out_fl);

    ID3D11ComputeShader *cs[5] = {NULL};
    for (int i = 0; i < 5; ++i) {
        hr = ID3D11Device_CreateComputeShader(dev,
                                              ID3D10Blob_GetBufferPointer(blobs[i]),
                                              ID3D10Blob_GetBufferSize(blobs[i]),
                                              NULL, &cs[i]);
        assert(SUCCEEDED(hr) && cs[i] != NULL);
    }

    test_kv_cert_gpu_parity(dev, ctx, cs[0], cs[1]);
    test_spec_tree_gpu_parity(dev, ctx, cs[2]);
    test_j2_tubular_gpu_parity(dev, ctx, cs[3], cs[4]);

    for (int i = 0; i < 5; ++i) {
        ID3D11ComputeShader_Release(cs[i]);
        ID3D10Blob_Release(blobs[i]);
    }
    ID3D11DeviceContext_Release(ctx);
    ID3D11Device_Release(dev);
    printf("All zcvid shader compile + D3D11 parity tests PASSED.\n");
    return 0;
}
#endif

