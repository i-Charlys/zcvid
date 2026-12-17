/*
 * zcvid_tropical_simplicial.h - Unified Semiring Algebra, Differentiable Greedy
 *                               (Gibbs Free Energy), Discrete Exterior Calculus on 2D
 *                               Simplicial Complexes, Local Dependency Analysis &
 *                               Speculative Parallel Tropical RDO with Selective Rollback
 *
 * Strict C11, zero per-solve dynamic allocations when caller supplies buffers or
 * uses reusable worker pool, portable Win32 + POSIX threads.
 */

#ifndef ZCVID_TROPICAL_SIMPLICIAL_H
#define ZCVID_TROPICAL_SIMPLICIAL_H

#include <stdint.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#if !defined(__STDC_NO_ATOMICS__)
#include <stdatomic.h>
#define ZCVID_TS_HAVE_ATOMICS 1
#else
#define ZCVID_TS_HAVE_ATOMICS 0
#endif

static inline void zc_ts_cpu_relax(void) {
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#if defined(_MSC_VER)
    YieldProcessor();
#else
    __asm__ volatile("pause" ::: "memory");
#endif
#elif defined(__aarch64__) || defined(_M_ARM64)
#if defined(_MSC_VER)
    __yield();
#else
    __asm__ volatile("yield" ::: "memory");
#endif
#endif
}

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
static inline size_t zc_ts_online_cpus(void) {
    DWORD n = GetActiveProcessorCount(ALL_PROCESSOR_GROUPS);
    return (n > 0) ? (size_t)n : 1u;
}
#else
#include <pthread.h>
#include <unistd.h>
static inline size_t zc_ts_online_cpus(void) {
    long n = sysconf(_SC_NPROCESSORS_ONLN);
    return (n > 0) ? (size_t)n : 1u;
}
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define ZCVID_TS_MODES 4u
#define ZCVID_TS_INF   1.0e30

typedef enum {
    ZCVID_TS_LINEAR = 0,      /* (+, *) */
    ZCVID_TS_TROPICAL = 1,    /* (min, +) -- Viterbi / Greedy RDO */
    ZCVID_TS_FREE_ENERGY = 2  /* (oplus_tau, +) -- Smooth Helmholtz Free Energy */
} zcvid_ts_semiring_t;

/* --------------------------------------------------------------------------
 * 1. Unified Semiring Algebra: Linear (+,*), Tropical (min,+), Free Energy
 * -------------------------------------------------------------------------- */

static inline double zc_ts_logsumexp_pair(double a, double b, double tau) {
    if (a >= ZCVID_TS_INF * 0.5) return b;
    if (b >= ZCVID_TS_INF * 0.5) return a;
    if (tau <= 1e-12) return (a < b) ? a : b;
    double lo = (a < b) ? a : b;
    double diff = fabs(a - b) / tau;
    if (diff > 50.0) return lo;
    return lo - tau * log1p(exp(-diff));
}

static inline void zcvid_ts_matvec(
    zcvid_ts_semiring_t ring,
    double tau,
    size_t rows,
    size_t cols,
    const double *A,
    const double *x,
    double *y) {
    for (size_t i = 0; i < rows; ++i) {
        double acc = (ring == ZCVID_TS_LINEAR) ? 0.0 : ZCVID_TS_INF;
        for (size_t j = 0; j < cols; ++j) {
            double aij = A[i * cols + j];
            double xj  = x[j];
            if (ring == ZCVID_TS_LINEAR) {
                acc += aij * xj;
            } else {
                double prod = (aij >= ZCVID_TS_INF * 0.5 || xj >= ZCVID_TS_INF * 0.5)
                    ? ZCVID_TS_INF
                    : (aij + xj);
                if (ring == ZCVID_TS_TROPICAL) {
                    if (prod < acc) acc = prod;
                } else {
                    acc = zc_ts_logsumexp_pair(acc, prod, tau);
                }
            }
        }
        y[i] = acc;
    }
}

static inline void zcvid_ts_matmul(
    zcvid_ts_semiring_t ring,
    double tau,
    size_t m,
    size_t k,
    size_t n,
    const double *A,
    const double *B,
    double *C) {
    for (size_t i = 0; i < m; ++i) {
        for (size_t j = 0; j < n; ++j) {
            double acc = (ring == ZCVID_TS_LINEAR) ? 0.0 : ZCVID_TS_INF;
            for (size_t p = 0; p < k; ++p) {
                double aip = A[i * k + p];
                double bpj = B[p * n + j];
                if (ring == ZCVID_TS_LINEAR) {
                    acc += aip * bpj;
                } else {
                    double prod = (aip >= ZCVID_TS_INF * 0.5 || bpj >= ZCVID_TS_INF * 0.5)
                        ? ZCVID_TS_INF
                        : (aip + bpj);
                    if (ring == ZCVID_TS_TROPICAL) {
                        if (prod < acc) acc = prod;
                    } else {
                        acc = zc_ts_logsumexp_pair(acc, prod, tau);
                    }
                }
            }
            C[i * n + j] = acc;
        }
    }
}

/* --------------------------------------------------------------------------
 * 2. Differentiable Greedy & Minimal Physical Law (Helmholtz Free Energy)
 *    F_tau(E) = -tau * ln(sum_m exp(-E_m / tau)) = E[E] - tau * H(p)
 *    d F_tau / d E_m = p_m = softmax(-E / tau)_m
 * -------------------------------------------------------------------------- */

typedef struct {
    double free_energy;
    double expected_energy;
    double entropy;
    double min_energy;
    size_t argmin_idx;
} zcvid_ts_free_energy_res_t;

static inline zcvid_ts_free_energy_res_t zcvid_ts_free_energy_eval(
    const double *energies,
    size_t k,
    double tau,
    double *out_grad_probs) {
    zcvid_ts_free_energy_res_t res;
    res.free_energy = 0.0;
    res.expected_energy = 0.0;
    res.entropy = 0.0;
    res.min_energy = (k > 0u) ? energies[0] : 0.0;
    res.argmin_idx = 0u;
    if (k == 0u) return res;

    for (size_t i = 1; i < k; ++i) {
        if (energies[i] < res.min_energy) {
            res.min_energy = energies[i];
            res.argmin_idx = i;
        }
    }

    if (tau <= 1e-12) {
        res.free_energy = res.min_energy;
        res.expected_energy = res.min_energy;
        res.entropy = 0.0;
        if (out_grad_probs) {
            for (size_t i = 0; i < k; ++i) {
                out_grad_probs[i] = (i == res.argmin_idx) ? 1.0 : 0.0;
            }
        }
        return res;
    }

    double sum_w = 0.0;
    for (size_t i = 0; i < k; ++i) {
        double arg = -(energies[i] - res.min_energy) / tau;
        sum_w += (arg < -700.0) ? 0.0 : exp(arg);
    }
    res.free_energy = res.min_energy - tau * log(sum_w);

    double ee = 0.0;
    double ent = 0.0;
    for (size_t i = 0; i < k; ++i) {
        double arg = -(energies[i] - res.min_energy) / tau;
        double w = (arg < -700.0) ? 0.0 : exp(arg);
        double p = w / sum_w;
        if (out_grad_probs) out_grad_probs[i] = p;
        ee += p * energies[i];
        if (p > 1e-300) ent -= p * log(p);
    }
    res.expected_energy = ee;
    res.entropy = ent;
    return res;
}

static inline double zcvid_ts_diff_greedy_tune(
    const double *distortion,
    const double *rate,
    size_t k,
    double tau,
    double target_rate,
    double init_lambda,
    double lr,
    int iters) {
    double lam = (init_lambda > 0.0) ? init_lambda : 0.01;
    double ebuf[64], pbuf[64];
    if (k == 0u || k > 64u) return lam;
    for (int it = 0; it < iters; ++it) {
        for (size_t i = 0; i < k; ++i) {
            ebuf[i] = distortion[i] + lam * rate[i];
        }
        zcvid_ts_free_energy_eval(ebuf, k, tau, pbuf);
        double er = 0.0;
        for (size_t i = 0; i < k; ++i) er += pbuf[i] * rate[i];
        double grad_lam = er - target_rate;
        lam += lr * grad_lam;
        if (lam < 1e-5) lam = 1e-5;
        if (lam > 1e5) lam = 1e5;
    }
    return lam;
}

/* --------------------------------------------------------------------------
 * 3. 2D Simplicial Complex K = (V, E, F) & Discrete Exterior Calculus
 *    Each cell (x,y)..(x+1,y+1) triangulated along (x,y)--(x+1,y+1):
 *      - d0(phi)(u,v) = phi(v) - phi(u)
 *      - d1(w)(u,v,t) = w(u,v) + w(v,t) - w(u,t)
 *      - Exact discrete Stokes identity: d1(d0(phi)) == 0 identically!
 * -------------------------------------------------------------------------- */

static inline int32_t zcvid_ts_simplicial_d1_d0_max_abs(
    const int32_t *phi,
    size_t w,
    size_t h,
    int64_t *out_hodge_energy) {
    int64_t hodge = 0;
    int32_t max_curl = 0;
    if (w < 2u || h < 2u || !phi) {
        if (out_hodge_energy) *out_hodge_energy = 0;
        return 0;
    }
    for (size_t y = 0; y < h; ++y) {
        for (size_t x = 0; x < w; ++x) {
            size_t idx = y * w + x;
            if (x + 1u < w) {
                int64_t dh = (int64_t)phi[idx + 1u] - (int64_t)phi[idx];
                hodge += dh * dh;
            }
            if (y + 1u < h) {
                int64_t dv = (int64_t)phi[idx + w] - (int64_t)phi[idx];
                hodge += dv * dv;
            }
            if (x + 1u < w && y + 1u < h) {
                int64_t p00 = phi[idx];
                int64_t p10 = phi[idx + 1u];
                int64_t p01 = phi[idx + w];
                int64_t p11 = phi[idx + w + 1u];
                int64_t d0_h0 = p10 - p00;
                int64_t d0_v1 = p11 - p10;
                int64_t d0_diag = p11 - p00;
                int64_t d0_v0 = p01 - p00;
                int64_t d0_h1 = p11 - p01;
                hodge += d0_diag * d0_diag;
                int64_t c_upper = d0_h0 + d0_v1 - d0_diag;
                int64_t c_lower = d0_v0 + d0_h1 - d0_diag;
                int32_t au = (int32_t)(c_upper < 0 ? -c_upper : c_upper);
                int32_t al = (int32_t)(c_lower < 0 ? -c_lower : c_lower);
                if (au > max_curl) max_curl = au;
                if (al > max_curl) max_curl = al;
            }
        }
    }
    if (out_hodge_energy) *out_hodge_energy = hodge;
    return max_curl;
}

static inline int32_t zcvid_ts_simplex_planar_pred(int32_t left, int32_t top, int32_t tl) {
    return left + top - tl;
}

/* --------------------------------------------------------------------------
 * 4. Local Dependency Analysis & Speculative Parallel Tropical RDO
 *    with Selective Rollback
 * -------------------------------------------------------------------------- */

typedef struct {
    double edge_cost[ZCVID_TS_MODES][ZCVID_TS_MODES]; /* cost when neighbor has mode c != m */
    double tl_diag_bonus;                             /* extra penalty when m disagrees with TL too */
} zcvid_ts_coupling_t;

typedef struct {
    size_t rounds;
    size_t total_evals;
    size_t rollbacks;
    double spec_hit_rate;
} zcvid_ts_spec_stats_t;

typedef struct {
    uint8_t left;
    uint8_t top;
    uint8_t tl;
    uint8_t valid;
} zc_ts_ctx_t;

static inline zc_ts_ctx_t zc_ts_read_ctx(
    const uint8_t *modes, size_t bw, size_t x, size_t y) {
    zc_ts_ctx_t c;
    c.left  = (x > 0u) ? modes[y * bw + (x - 1u)] : 0u;
    c.top   = (y > 0u) ? modes[(y - 1u) * bw + x] : 0u;
    c.tl    = (x > 0u && y > 0u) ? modes[(y - 1u) * bw + (x - 1u)] : 0u;
    c.valid = 1u;
    return c;
}

static inline uint8_t zc_ts_eval_block(
    const double *energies_row,
    const zcvid_ts_coupling_t *coupling,
    zc_ts_ctx_t ctx,
    size_t x,
    size_t y) {
    uint8_t best_m = 0u;
    double best_cost = ZCVID_TS_INF;
    for (uint8_t m = 0u; m < (uint8_t)ZCVID_TS_MODES; ++m) {
        double e = energies_row[m];
        if (x > 0u) e += coupling->edge_cost[m][ctx.left];
        if (y > 0u) e += coupling->edge_cost[m][ctx.top];
        if (x > 0u && y > 0u && m != ctx.tl) e += coupling->tl_diag_bonus;
        if (e < best_cost) {
            best_cost = e;
            best_m = m;
        }
    }
    return best_m;
}

static inline void zcvid_ts_rdo_seq(
    size_t bw,
    size_t bh,
    const double *energies,
    const zcvid_ts_coupling_t *coupling,
    uint8_t *out_modes) {
    if (!bw || !bh || !energies || !coupling || !out_modes) return;
    for (size_t y = 0; y < bh; ++y) {
        for (size_t x = 0; x < bw; ++x) {
            size_t v = y * bw + x;
            zc_ts_ctx_t ctx = zc_ts_read_ctx(out_modes, bw, x, y);
            out_modes[v] = zc_ts_eval_block(
                energies + v * ZCVID_TS_MODES, coupling, ctx, x, y);
        }
    }
}

#define ZCVID_TS_MAX_THREADS 16u

typedef struct zc_ts_pool_s zcvid_ts_pool_t;

typedef struct {
    zcvid_ts_pool_t *pool;
    size_t tid;
} zc_ts_worker_arg_t;

typedef struct {
    size_t bw;
    size_t bh;
    const double *energies;
    const zcvid_ts_coupling_t *coupling;
    const uint8_t *mode_cur;
    const uint8_t *ctx_init;
    uint8_t *mode_next;
    zc_ts_ctx_t *ctx_used;
    const size_t *dirty_list;
    size_t n_items;
    int is_round0;
} zc_ts_job_t;

struct zc_ts_pool_s {
    size_t nthreads;
    int stop;
    size_t epoch;
    size_t done_count;
#if ZCVID_TS_HAVE_ATOMICS
    _Alignas(64) atomic_size_t a_epoch;
    _Alignas(64) atomic_size_t a_done;
    _Alignas(64) atomic_size_t a_sleeping;
    _Alignas(64) atomic_int a_stop;
#endif
    zc_ts_job_t job;
    zc_ts_worker_arg_t args[ZCVID_TS_MAX_THREADS];
    /* Reusable per-pool scratch buffers to avoid per-solve malloc/free */
    uint8_t *scratch_mode_next;
    zc_ts_ctx_t *scratch_ctx_used;
    size_t *scratch_dirty_a;
    size_t *scratch_dirty_b;
    uint32_t *scratch_seen_gen;
    size_t scratch_cap;
    uint32_t gen_counter;
#if defined(_WIN32)
    HANDLE threads[ZCVID_TS_MAX_THREADS];
    CRITICAL_SECTION mu;
    CONDITION_VARIABLE cv_work;
    CONDITION_VARIABLE cv_done;
#else
    pthread_t threads[ZCVID_TS_MAX_THREADS];
    pthread_mutex_t mu;
    pthread_cond_t cv_work;
    pthread_cond_t cv_done;
#endif
};

static inline void zc_ts_exec_slice(const zc_ts_job_t *job, size_t start, size_t end) {
    size_t bw = job->bw;
    if (job->is_round0) {
        size_t y = start / bw;
        size_t x = start % bw;
        for (size_t i = start; i < end; ++i) {
            zc_ts_ctx_t ctx = job->ctx_init
                ? zc_ts_read_ctx(job->ctx_init, bw, x, y)
                : (zc_ts_ctx_t){0u, 0u, 0u, 1u};
            job->mode_next[i] = zc_ts_eval_block(
                job->energies + i * ZCVID_TS_MODES, job->coupling, ctx, x, y);
            job->ctx_used[i] = ctx;
            if (++x == bw) {
                x = 0u;
                ++y;
            }
        }
    } else {
        for (size_t i = start; i < end; ++i) {
            size_t v = job->dirty_list[i];
            size_t y = v / bw;
            size_t x = v % bw;
            zc_ts_ctx_t ctx = zc_ts_read_ctx(job->mode_cur, bw, x, y);
            job->mode_next[v] = zc_ts_eval_block(
                job->energies + v * ZCVID_TS_MODES, job->coupling, ctx, x, y);
            job->ctx_used[v] = ctx;
        }
    }
}

#if defined(_WIN32)
static DWORD WINAPI zc_ts_worker_proc(LPVOID raw) {
#else
static void *zc_ts_worker_proc(void *raw) {
#endif
    zc_ts_worker_arg_t *arg = (zc_ts_worker_arg_t *)raw;
    zcvid_ts_pool_t *p = arg->pool;
    size_t tid = arg->tid;
    size_t seen = 0u;
    for (;;) {
#if ZCVID_TS_HAVE_ATOMICS
        int do_stop = 0;
        for (unsigned spin = 0u; spin < 512u; ++spin) {
            if (atomic_load_explicit(&p->a_stop, memory_order_acquire)) {
                do_stop = 1;
                break;
            }
            if (atomic_load_explicit(&p->a_epoch, memory_order_acquire) != seen) {
                break;
            }
            zc_ts_cpu_relax();
        }
        if (!do_stop && atomic_load_explicit(&p->a_epoch, memory_order_acquire) == seen) {
#if defined(_WIN32)
            EnterCriticalSection(&p->mu);
            atomic_fetch_add_explicit(&p->a_sleeping, 1u, memory_order_acq_rel);
            while (!atomic_load_explicit(&p->a_stop, memory_order_acquire) &&
                   atomic_load_explicit(&p->a_epoch, memory_order_acquire) == seen) {
                SleepConditionVariableCS(&p->cv_work, &p->mu, INFINITE);
            }
            atomic_fetch_sub_explicit(&p->a_sleeping, 1u, memory_order_acq_rel);
            do_stop = atomic_load_explicit(&p->a_stop, memory_order_acquire);
            LeaveCriticalSection(&p->mu);
#else
            pthread_mutex_lock(&p->mu);
            atomic_fetch_add_explicit(&p->a_sleeping, 1u, memory_order_acq_rel);
            while (!atomic_load_explicit(&p->a_stop, memory_order_acquire) &&
                   atomic_load_explicit(&p->a_epoch, memory_order_acquire) == seen) {
                pthread_cond_wait(&p->cv_work, &p->mu);
            }
            atomic_fetch_sub_explicit(&p->a_sleeping, 1u, memory_order_acq_rel);
            do_stop = atomic_load_explicit(&p->a_stop, memory_order_acquire);
            pthread_mutex_unlock(&p->mu);
#endif
        }
        if (do_stop) break;
        seen = atomic_load_explicit(&p->a_epoch, memory_order_acquire);
        zc_ts_job_t job = p->job;
        size_t nt = p->nthreads;
        size_t total = job.n_items;
        size_t start = (total * tid) / nt;
        size_t end   = (total * (tid + 1u)) / nt;
        if (start < end) zc_ts_exec_slice(&job, start, end);
        atomic_fetch_add_explicit(&p->a_done, 1u, memory_order_acq_rel);
#else
#if defined(_WIN32)
        EnterCriticalSection(&p->mu);
        while (!p->stop && p->epoch == seen) {
            SleepConditionVariableCS(&p->cv_work, &p->mu, INFINITE);
        }
        int do_stop = p->stop;
        seen = p->epoch;
        zc_ts_job_t job = p->job;
        LeaveCriticalSection(&p->mu);
#else
        pthread_mutex_lock(&p->mu);
        while (!p->stop && p->epoch == seen) {
            pthread_cond_wait(&p->cv_work, &p->mu);
        }
        int do_stop = p->stop;
        seen = p->epoch;
        zc_ts_job_t job = p->job;
        pthread_mutex_unlock(&p->mu);
#endif
        if (do_stop) break;
        size_t nt = p->nthreads;
        size_t total = job.n_items;
        size_t start = (total * tid) / nt;
        size_t end   = (total * (tid + 1u)) / nt;
        if (start < end) zc_ts_exec_slice(&job, start, end);
#if defined(_WIN32)
        EnterCriticalSection(&p->mu);
        p->done_count++;
        if (p->done_count == nt) WakeAllConditionVariable(&p->cv_done);
        LeaveCriticalSection(&p->mu);
#else
        pthread_mutex_lock(&p->mu);
        p->done_count++;
        if (p->done_count == nt) pthread_cond_broadcast(&p->cv_done);
        pthread_mutex_unlock(&p->mu);
#endif
#endif /* ZCVID_TS_HAVE_ATOMICS */
    }
#if defined(_WIN32)
    return 0;
#else
    return NULL;
#endif
}

static inline bool zcvid_ts_pool_init(zcvid_ts_pool_t *p, size_t nthreads) {
    if (!p) return false;
    memset(p, 0, sizeof(*p));
    if (nthreads < 1u) nthreads = 1u;
    size_t hw = zc_ts_online_cpus();
    if (hw > 0u && nthreads > hw) nthreads = hw;
    if (nthreads > ZCVID_TS_MAX_THREADS) nthreads = ZCVID_TS_MAX_THREADS;
    p->nthreads = nthreads;
#if ZCVID_TS_HAVE_ATOMICS
    atomic_init(&p->a_epoch, 0u);
    atomic_init(&p->a_done, 0u);
    atomic_init(&p->a_sleeping, 0u);
    atomic_init(&p->a_stop, 0);
#endif
    if (nthreads == 1u) return true;
#if defined(_WIN32)
    InitializeCriticalSection(&p->mu);
    InitializeConditionVariable(&p->cv_work);
    InitializeConditionVariable(&p->cv_done);
#else
    if (pthread_mutex_init(&p->mu, NULL) != 0) {
        p->nthreads = 1u;
        return false;
    }
    if (pthread_cond_init(&p->cv_work, NULL) != 0) {
        pthread_mutex_destroy(&p->mu);
        p->nthreads = 1u;
        return false;
    }
    if (pthread_cond_init(&p->cv_done, NULL) != 0) {
        pthread_cond_destroy(&p->cv_work);
        pthread_mutex_destroy(&p->mu);
        p->nthreads = 1u;
        return false;
    }
#endif
    for (size_t t = 0u; t < nthreads; ++t) {
        p->args[t].pool = p;
        p->args[t].tid = t;
#if defined(_WIN32)
        p->threads[t] = CreateThread(NULL, 0, zc_ts_worker_proc, &p->args[t], 0, NULL);
        if (!p->threads[t]) {
            if (t > 0u) {
#if ZCVID_TS_HAVE_ATOMICS
                atomic_store_explicit(&p->a_stop, 1, memory_order_release);
#endif
                EnterCriticalSection(&p->mu);
                p->stop = 1;
                WakeAllConditionVariable(&p->cv_work);
                LeaveCriticalSection(&p->mu);
                for (size_t j = 0u; j < t; ++j) {
                    WaitForSingleObject(p->threads[j], INFINITE);
                    CloseHandle(p->threads[j]);
                    p->threads[j] = NULL;
                }
            }
            DeleteCriticalSection(&p->mu);
            p->nthreads = 1u;
            return false;
        }
#else
        if (pthread_create(&p->threads[t], NULL, zc_ts_worker_proc, &p->args[t]) != 0) {
            if (t > 0u) {
#if ZCVID_TS_HAVE_ATOMICS
                atomic_store_explicit(&p->a_stop, 1, memory_order_release);
#endif
                pthread_mutex_lock(&p->mu);
                p->stop = 1;
                pthread_cond_broadcast(&p->cv_work);
                pthread_mutex_unlock(&p->mu);
                for (size_t j = 0u; j < t; ++j) {
                    pthread_join(p->threads[j], NULL);
                }
            }
            pthread_cond_destroy(&p->cv_done);
            pthread_cond_destroy(&p->cv_work);
            pthread_mutex_destroy(&p->mu);
            p->nthreads = 1u;
            return false;
        }
#endif
    }
    return true;
}

static inline void zcvid_ts_pool_destroy(zcvid_ts_pool_t *p) {
    if (!p) return;
    if (p->nthreads > 1u) {
#if ZCVID_TS_HAVE_ATOMICS
        atomic_store_explicit(&p->a_stop, 1, memory_order_release);
#endif
#if defined(_WIN32)
        EnterCriticalSection(&p->mu);
        p->stop = 1;
        WakeAllConditionVariable(&p->cv_work);
        LeaveCriticalSection(&p->mu);
        for (size_t t = 0u; t < p->nthreads; ++t) {
            if (p->threads[t]) {
                WaitForSingleObject(p->threads[t], INFINITE);
                CloseHandle(p->threads[t]);
            }
        }
        DeleteCriticalSection(&p->mu);
#else
        pthread_mutex_lock(&p->mu);
        p->stop = 1;
        pthread_cond_broadcast(&p->cv_work);
        pthread_mutex_unlock(&p->mu);
        for (size_t t = 0u; t < p->nthreads; ++t) {
            pthread_join(p->threads[t], NULL);
        }
        pthread_mutex_destroy(&p->mu);
        pthread_cond_destroy(&p->cv_work);
        pthread_cond_destroy(&p->cv_done);
#endif
    }
    free(p->scratch_mode_next);
    free(p->scratch_ctx_used);
    free(p->scratch_dirty_a);
    free(p->scratch_dirty_b);
    free(p->scratch_seen_gen);
    p->scratch_mode_next = NULL;
    p->scratch_ctx_used = NULL;
    p->scratch_dirty_a = NULL;
    p->scratch_dirty_b = NULL;
    p->scratch_seen_gen = NULL;
    p->scratch_cap = 0u;
    p->nthreads = 0u;
}

static inline void zc_ts_pool_run(zcvid_ts_pool_t *p, const zc_ts_job_t *job) {
    if (!p || p->nthreads <= 1u || job->n_items < 4096u) {
        zc_ts_exec_slice(job, 0u, job->n_items);
        return;
    }
#if ZCVID_TS_HAVE_ATOMICS
    p->job = *job;
    atomic_store_explicit(&p->a_done, 0u, memory_order_relaxed);
    size_t next_ep = atomic_load_explicit(&p->a_epoch, memory_order_relaxed) + 1u;
    atomic_store_explicit(&p->a_epoch, next_ep, memory_order_release);
    if (atomic_load_explicit(&p->a_sleeping, memory_order_acquire) > 0u) {
#if defined(_WIN32)
        EnterCriticalSection(&p->mu);
        WakeAllConditionVariable(&p->cv_work);
        LeaveCriticalSection(&p->mu);
#else
        pthread_mutex_lock(&p->mu);
        pthread_cond_broadcast(&p->cv_work);
        pthread_mutex_unlock(&p->mu);
#endif
    }
    while (atomic_load_explicit(&p->a_done, memory_order_acquire) < p->nthreads) {
        zc_ts_cpu_relax();
    }
#else
#if defined(_WIN32)
    EnterCriticalSection(&p->mu);
    p->job = *job;
    p->done_count = 0u;
    p->epoch++;
    WakeAllConditionVariable(&p->cv_work);
    while (p->done_count < p->nthreads) {
        SleepConditionVariableCS(&p->cv_done, &p->mu, INFINITE);
    }
    LeaveCriticalSection(&p->mu);
#else
    pthread_mutex_lock(&p->mu);
    p->job = *job;
    p->done_count = 0u;
    p->epoch++;
    pthread_cond_broadcast(&p->cv_work);
    while (p->done_count < p->nthreads) {
        pthread_cond_wait(&p->cv_done, &p->mu);
    }
    pthread_mutex_unlock(&p->mu);
#endif
#endif /* ZCVID_TS_HAVE_ATOMICS */
}

static inline bool zc_ts_pool_ensure_scratch(zcvid_ts_pool_t *pool, size_t n) {
    if (pool->scratch_cap >= n) return true;
    uint8_t *mn = (uint8_t *)realloc(pool->scratch_mode_next, n * sizeof(uint8_t));
    if (!mn) return false;
    pool->scratch_mode_next = mn;
    zc_ts_ctx_t *cu = (zc_ts_ctx_t *)realloc(pool->scratch_ctx_used, n * sizeof(zc_ts_ctx_t));
    if (!cu) return false;
    pool->scratch_ctx_used = cu;
    size_t *da = (size_t *)realloc(pool->scratch_dirty_a, n * sizeof(size_t));
    if (!da) return false;
    pool->scratch_dirty_a = da;
    size_t *db = (size_t *)realloc(pool->scratch_dirty_b, n * sizeof(size_t));
    if (!db) return false;
    pool->scratch_dirty_b = db;
    uint32_t *sg = (uint32_t *)realloc(pool->scratch_seen_gen, n * sizeof(uint32_t));
    if (!sg) return false;
    if (n > pool->scratch_cap) {
        memset(sg + pool->scratch_cap, 0, (n - pool->scratch_cap) * sizeof(uint32_t));
    }
    pool->scratch_seen_gen = sg;
    pool->scratch_cap = n;
    return true;
}

static inline bool zcvid_ts_rdo_spec_solve(
    zcvid_ts_pool_t *pool,
    size_t bw,
    size_t bh,
    const double *energies,
    const zcvid_ts_coupling_t *coupling,
    const uint8_t *init_pred,
    uint8_t *out_modes,
    zcvid_ts_spec_stats_t *out_stats) {
    if (!bw || !bh || !energies || !coupling || !out_modes) return false;
    if (bw > SIZE_MAX / bh) return false;
    size_t n = bw * bh;
    if (n > SIZE_MAX / sizeof(zc_ts_ctx_t) || n > SIZE_MAX / sizeof(size_t)) return false;

    uint8_t *mode_next = NULL;
    zc_ts_ctx_t *ctx_used = NULL;
    size_t *dirty = NULL;
    size_t *next_dirty = NULL;
    uint32_t *seen_gen = NULL;
    bool own_bufs = false;
    uint32_t gen = 1u;

    if (pool) {
        if (!zc_ts_pool_ensure_scratch(pool, n)) return false;
        mode_next = pool->scratch_mode_next;
        ctx_used = pool->scratch_ctx_used;
        dirty = pool->scratch_dirty_a;
        next_dirty = pool->scratch_dirty_b;
        seen_gen = pool->scratch_seen_gen;
        gen = ++pool->gen_counter;
        if (gen == 0u) {
            memset(seen_gen, 0, n * sizeof(uint32_t));
            gen = ++pool->gen_counter;
        }
    } else {
        own_bufs = true;
        mode_next = (uint8_t *)malloc(n * sizeof(uint8_t));
        ctx_used = (zc_ts_ctx_t *)malloc(n * sizeof(zc_ts_ctx_t));
        dirty = (size_t *)malloc(n * sizeof(size_t));
        next_dirty = (size_t *)malloc(n * sizeof(size_t));
        seen_gen = (uint32_t *)calloc(n, sizeof(uint32_t));
        if (!mode_next || !ctx_used || !dirty || !next_dirty || !seen_gen) {
            free(mode_next);
            free(ctx_used);
            free(dirty);
            free(next_dirty);
            free(seen_gen);
            return false;
        }
    }

    /* Round 0: full speculative evaluation using predicted causal contexts */
    zc_ts_job_t job0;
    job0.bw = bw;
    job0.bh = bh;
    job0.energies = energies;
    job0.coupling = coupling;
    job0.mode_cur = out_modes;
    job0.ctx_init = init_pred;
    job0.mode_next = out_modes;
    job0.ctx_used = ctx_used;
    job0.dirty_list = dirty;
    job0.n_items = n;
    job0.is_round0 = 1;
    zc_ts_pool_run(pool, &job0);

    size_t rounds = 1u;
    size_t evals = n;
    size_t rollbacks = 0u;
    size_t max_rounds = bw + bh + 2u;

    /* Initial 1-hop dependency scan after Round 0 */
    size_t ndirty = 0u;
    for (size_t y = 0u; y < bh; ++y) {
        size_t row_off = y * bw;
        for (size_t x = 0u; x < bw; ++x) {
            size_t v = row_off + x;
            zc_ts_ctx_t actual = zc_ts_read_ctx(out_modes, bw, x, y);
            zc_ts_ctx_t prev   = ctx_used[v];
            if (actual.left != prev.left || actual.top != prev.top || actual.tl != prev.tl) {
                dirty[ndirty++] = v;
            }
        }
    }

    while (ndirty > 0u && rounds < max_rounds) {
        /* Selective Rollback on dirty subset only */
        zc_ts_job_t job;
        job.bw = bw;
        job.bh = bh;
        job.energies = energies;
        job.coupling = coupling;
        job.mode_cur = out_modes;
        job.ctx_init = NULL;
        job.mode_next = mode_next;
        job.ctx_used = ctx_used;
        job.dirty_list = dirty;
        job.n_items = ndirty;
        job.is_round0 = 0;
        zc_ts_pool_run(pool, &job);

        size_t nchanged = 0u;
        for (size_t i = 0u; i < ndirty; ++i) {
            size_t v = dirty[i];
            uint8_t nm = mode_next[v];
            if (nm != out_modes[v]) {
                out_modes[v] = nm;
                dirty[nchanged++] = v;
            }
        }

        rounds++;
        evals += ndirty;
        rollbacks += ndirty;
        if (nchanged == 0u || rounds >= max_rounds) {
            ndirty = 0u;
            break;
        }

        /* Propagate only to 1-hop causal children (R, B, BR) of changed blocks */
        gen++;
        if (gen == 0u) {
            memset(seen_gen, 0, n * sizeof(uint32_t));
            gen = 1u;
        }
        size_t nnext = 0u;
        for (size_t i = 0u; i < nchanged; ++i) {
            size_t v = dirty[i];
            size_t y = v / bw;
            size_t x = v % bw;
            if (x + 1u < bw) {
                size_t w = v + 1u;
                if (seen_gen[w] != gen) {
                    seen_gen[w] = gen;
                    zc_ts_ctx_t actual = zc_ts_read_ctx(out_modes, bw, x + 1u, y);
                    zc_ts_ctx_t prev   = ctx_used[w];
                    if (actual.left != prev.left || actual.top != prev.top || actual.tl != prev.tl) {
                        next_dirty[nnext++] = w;
                    }
                }
            }
            if (y + 1u < bh) {
                size_t w = v + bw;
                if (seen_gen[w] != gen) {
                    seen_gen[w] = gen;
                    zc_ts_ctx_t actual = zc_ts_read_ctx(out_modes, bw, x, y + 1u);
                    zc_ts_ctx_t prev   = ctx_used[w];
                    if (actual.left != prev.left || actual.top != prev.top || actual.tl != prev.tl) {
                        next_dirty[nnext++] = w;
                    }
                }
            }
            if (x + 1u < bw && y + 1u < bh) {
                size_t w = v + bw + 1u;
                if (seen_gen[w] != gen) {
                    seen_gen[w] = gen;
                    zc_ts_ctx_t actual = zc_ts_read_ctx(out_modes, bw, x + 1u, y + 1u);
                    zc_ts_ctx_t prev   = ctx_used[w];
                    if (actual.left != prev.left || actual.top != prev.top || actual.tl != prev.tl) {
                        next_dirty[nnext++] = w;
                    }
                }
            }
        }
        size_t *tmp = dirty;
        dirty = next_dirty;
        next_dirty = tmp;
        ndirty = nnext;
    }

    if (pool) {
        pool->gen_counter = gen;
    }

    if (out_stats) {
        out_stats->rounds = rounds;
        out_stats->total_evals = evals;
        out_stats->rollbacks = rollbacks;
        out_stats->spec_hit_rate = (n > 0u) ? ((double)n / (double)evals) : 1.0;
    }

    if (own_bufs) {
        free(mode_next);
        free(ctx_used);
        free(dirty);
        free(next_dirty);
        free(seen_gen);
    }
    return true;
}

#ifdef __cplusplus
}
#endif

#endif /* ZCVID_TROPICAL_SIMPLICIAL_H */
