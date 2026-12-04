/**
 * @file zcvid_simd.h
 * @brief Portable C11 architecture detection, runtime SIMD dispatch,
 *        spin-wait relax, and bit-scan primitives for zcvid.
 *
 * Supports x86_64 (AVX2 with runtime CPUID + OSXSAVE/XGETBV check),
 * ARM64 / ARM32 (NEON), RISC-V 64, and pure C11 scalar fallback.
 */

#ifndef ZCVID_SIMD_H
#define ZCVID_SIMD_H

#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>

/* =========================================================================
 * Architecture & ISA Detection Macros
 * ========================================================================= */

#if defined(__x86_64__) || defined(_M_X64)
#define ZCVID_ARCH_X86_64 1
#else
#define ZCVID_ARCH_X86_64 0
#endif

#if defined(__i386__) || defined(_M_IX86)
#define ZCVID_ARCH_X86_32 1
#else
#define ZCVID_ARCH_X86_32 0
#endif

#if defined(__aarch64__) || defined(_M_ARM64)
#define ZCVID_ARCH_ARM64 1
#else
#define ZCVID_ARCH_ARM64 0
#endif

#if (defined(__arm__) || defined(_M_ARM)) && !ZCVID_ARCH_ARM64
#define ZCVID_ARCH_ARM32 1
#else
#define ZCVID_ARCH_ARM32 0
#endif

#if defined(__riscv) && defined(__riscv_xlen) && (__riscv_xlen == 64)
#define ZCVID_ARCH_RISCV64 1
#else
#define ZCVID_ARCH_RISCV64 0
#endif

#if (ZCVID_ARCH_X86_64 || ZCVID_ARCH_X86_32) && defined(__AVX2__)
#define ZCVID_HAVE_AVX2 1
#else
#define ZCVID_HAVE_AVX2 0
#endif

#if defined(__ARM_NEON) || defined(__ARM_NEON__) || ZCVID_ARCH_ARM64
#define ZCVID_HAVE_NEON 1
#else
#define ZCVID_HAVE_NEON 0
#endif

/* =========================================================================
 * Conditional Intrinsics & CPUID Headers
 * ========================================================================= */

#if defined(_MSC_VER)
#include <intrin.h>
#endif

#if ZCVID_HAVE_AVX2 || (defined(_MSC_VER) && (ZCVID_ARCH_X86_64 || ZCVID_ARCH_X86_32))
#include <immintrin.h>
#endif

#if !defined(_MSC_VER) && (ZCVID_ARCH_X86_64 || ZCVID_ARCH_X86_32)
#include <cpuid.h>
#endif

#if ZCVID_HAVE_NEON
#if defined(_MSC_VER) && ZCVID_ARCH_ARM64
#include <arm64_neon.h>
#else
#include <arm_neon.h>
#endif
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================================
 * Portable Alignment & Spin-Wait Relax
 * ========================================================================= */

#if defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
#define ZCVID_SIMD_ALIGNAS(n) _Alignas(n)
#elif defined(_MSC_VER)
#define ZCVID_SIMD_ALIGNAS(n) __declspec(align(n))
#else
#define ZCVID_SIMD_ALIGNAS(n) __attribute__((aligned(n)))
#endif

#if ZCVID_ARCH_X86_64 || ZCVID_ARCH_X86_32
#if defined(_MSC_VER)
#define ZCVID_CPU_RELAX() _mm_pause()
#else
#define ZCVID_CPU_RELAX() __asm__ __volatile__("pause" ::: "memory")
#endif
#elif ZCVID_ARCH_ARM64 || ZCVID_ARCH_ARM32
#if defined(_MSC_VER)
#define ZCVID_CPU_RELAX() __yield()
#else
#define ZCVID_CPU_RELAX() __asm__ __volatile__("yield" ::: "memory")
#endif
#else
#if defined(__GNUC__) || defined(__clang__)
#define ZCVID_CPU_RELAX() __asm__ __volatile__("" ::: "memory")
#else
#define ZCVID_CPU_RELAX() atomic_signal_fence(memory_order_seq_cst)
#endif
#endif

/* =========================================================================
 * Portable Bit-Scan Helpers (ctz32, ctz64, clz32)
 * ========================================================================= */

static inline uint32_t zcvid_ctz32(uint32_t x) {
    if (x == 0U) {
        return 32U;
    }
#if defined(__GNUC__) || defined(__clang__)
    return (uint32_t)__builtin_ctz(x);
#elif defined(_MSC_VER)
    unsigned long idx = 0;
    _BitScanForward(&idx, x);
    return (uint32_t)idx;
#else
    uint32_t n = 0U;
    while ((x & 1U) == 0U) {
        x >>= 1;
        n++;
    }
    return n;
#endif
}

static inline uint32_t zcvid_ctz64(uint64_t x) {
    if (x == 0ULL) {
        return 64U;
    }
#if defined(__GNUC__) || defined(__clang__)
    return (uint32_t)__builtin_ctzll(x);
#elif defined(_MSC_VER) && (defined(_M_X64) || defined(_M_ARM64))
    unsigned long idx = 0;
    _BitScanForward64(&idx, x);
    return (uint32_t)idx;
#elif defined(_MSC_VER)
    unsigned long idx = 0;
    if ((uint32_t)x != 0U) {
        _BitScanForward(&idx, (uint32_t)x);
        return (uint32_t)idx;
    }
    _BitScanForward(&idx, (uint32_t)(x >> 32));
    return 32U + (uint32_t)idx;
#else
    uint32_t n = 0U;
    while ((x & 1ULL) == 0ULL) {
        x >>= 1;
        n++;
    }
    return n;
#endif
}

static inline uint32_t zcvid_clz32(uint32_t x) {
    if (x == 0U) {
        return 32U;
    }
#if defined(__GNUC__) || defined(__clang__)
    return (uint32_t)__builtin_clz(x);
#elif defined(_MSC_VER)
    unsigned long idx = 0;
    _BitScanReverse(&idx, x);
    return 31U - (uint32_t)idx;
#else
    uint32_t n = 0U;
    while ((x & 0x80000000U) == 0U) {
        x <<= 1;
        n++;
    }
    return n;
#endif
}

/* =========================================================================
 * Runtime SIMD Dispatch & Scalar Override
 * ========================================================================= */

static inline atomic_int *zcvid_simd_force_ptr(void) {
    static atomic_int g_force_scalar = 0;
    return &g_force_scalar;
}

static inline void zcvid_simd_set_force_scalar(int force) {
    atomic_store_explicit(zcvid_simd_force_ptr(), force ? 1 : 0, memory_order_relaxed);
}

static inline int zcvid_simd_get_force_scalar(void) {
    return atomic_load_explicit(zcvid_simd_force_ptr(), memory_order_relaxed);
}

static inline int zcvid_simd_env_disabled(void) {
    static atomic_int g_env_disabled = -1;
    int cached = atomic_load_explicit(&g_env_disabled, memory_order_relaxed);
    if (cached >= 0) {
        return cached;
    }
    const char *env = getenv("ZCVID_DISABLE_SIMD");
    int dis = (env != NULL && env[0] == '1' && env[1] == '\0') ? 1 : 0;
    atomic_store_explicit(&g_env_disabled, dis, memory_order_relaxed);
    return dis;
}

static inline int zcvid_cpu_has_avx2_hw(void) {
#if ZCVID_HAVE_AVX2
    static atomic_int g_has_avx2_hw = -1;
    int cached = atomic_load_explicit(&g_has_avx2_hw, memory_order_relaxed);
    if (cached >= 0) {
        return cached;
    }
    int ok = 0;
#if defined(_MSC_VER)
    int regs[4] = { 0, 0, 0, 0 };
    __cpuid(regs, 0);
    if (regs[0] >= 7) {
        __cpuid(regs, 1);
        /* ECX bit 27 = OSXSAVE, bit 28 = AVX */
        if ((regs[2] & (1 << 27)) != 0 && (regs[2] & (1 << 28)) != 0) {
            unsigned long long xcr0 = _xgetbv(0);
            if ((xcr0 & 6ULL) == 6ULL) {
                __cpuidex(regs, 7, 0);
                /* EBX bit 5 = AVX2 */
                if ((regs[1] & (1 << 5)) != 0) {
                    ok = 1;
                }
            }
        }
    }
#else
    unsigned int max_leaf = __get_cpuid_max(0U, NULL);
    if (max_leaf >= 7U) {
        unsigned int eax = 0U, ebx = 0U, ecx = 0U, edx = 0U;
        __cpuid(1U, eax, ebx, ecx, edx);
        /* ECX bit 27 = OSXSAVE, bit 28 = AVX */
        if ((ecx & (1U << 27)) != 0U && (ecx & (1U << 28)) != 0U) {
            uint32_t xcr0_lo = 0U, xcr0_hi = 0U;
            __asm__ __volatile__("xgetbv" : "=a"(xcr0_lo), "=d"(xcr0_hi) : "c"(0U));
            (void)xcr0_hi;
            if ((xcr0_lo & 6U) == 6U) {
                __cpuid_count(7U, 0U, eax, ebx, ecx, edx);
                /* EBX bit 5 = AVX2 */
                if ((ebx & (1U << 5)) != 0U) {
                    ok = 1;
                }
            }
        }
    }
#endif
    atomic_store_explicit(&g_has_avx2_hw, ok, memory_order_relaxed);
    return ok;
#else
    return 0;
#endif
}

static inline int zcvid_cpu_has_avx2(void) {
#if ZCVID_HAVE_AVX2
    if (zcvid_simd_get_force_scalar() != 0) {
        return 0;
    }
    if (zcvid_simd_env_disabled() != 0) {
        return 0;
    }
    return zcvid_cpu_has_avx2_hw();
#else
    return 0;
#endif
}

static inline int zcvid_cpu_has_neon(void) {
#if ZCVID_HAVE_NEON
    if (zcvid_simd_get_force_scalar() != 0) {
        return 0;
    }
    if (zcvid_simd_env_disabled() != 0) {
        return 0;
    }
    return 1;
#else
    return 0;
#endif
}

static inline const char *zcvid_simd_active_name(void) {
    if (zcvid_cpu_has_avx2()) {
        return "AVX2";
    }
    if (zcvid_cpu_has_neon()) {
        return "NEON";
    }
    return "SCALAR";
}

#ifdef __cplusplus
}
#endif

#endif /* ZCVID_SIMD_H */
