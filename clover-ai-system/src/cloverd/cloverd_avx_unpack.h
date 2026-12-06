/*
 * cloverd_avx_unpack.h — AVX-512 / AVX2 (`_mm256_shuffle_epi8`) Nibble LUT Unpack & FMA Dot Product
 * (`clover-ai-system/src/cloverd/cloverd_avx_unpack.h`)
 *
 * Accelerates cold/pinned-RAM MoE experts, Layer-1 PLE rows, and CPU fallback paths for Clover's
 * 4-bit Hadamard `HG4-16R` weights with clean scalar fallback on non-x86 architectures.
 */
#ifndef CLOVERD_AVX_UNPACK_H
#define CLOVERD_AVX_UNPACK_H

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#include <immintrin.h>
#define CLOVERD_X86 1
#if defined(__GNUC__) || defined(__clang__)
#define CLOVERD_TARGET_AVX2 __attribute__((target("avx2,fma")))
#else
#define CLOVERD_TARGET_AVX2
#endif
#else
#define CLOVERD_X86 0
#define CLOVERD_TARGET_AVX2
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* Canonical 16-entry signed INT8 Lloyd-Max Gaussian / Hadamard codebook for HG4 */
static const int8_t CLOVERD_DEFAULT_LUT16_S8[16] = {
    -127, -96, -75, -58, -44, -31, -18, -6,
       6,  18,  31,  44,  58,  75,  96, 127
};

static inline float cloverd_fp16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t u;
    if (exp == 0u) {
        if (mant == 0u) {
            u = sign;
        } else {
            exp = 1u;
            while ((mant & 0x0400u) == 0u) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x03FFu;
            u = sign | ((exp + 112u) << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        u = sign | 0x7F800000u | (mant << 13);
    } else {
        u = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

/* Scalar reference: unpack `64` packed 4-bit bytes (`128` weights) and compute dot product with `x[128]`. */
static inline float cloverd_hg4_dot128_scalar(
    const uint8_t *packed64,
    const int8_t lut16_s8[16],
    float scale,
    const float *x128
) {
    float acc0 = 0.0f, acc1 = 0.0f;
    for (int j = 0; j < 64; j++) {
        uint8_t pk = packed64[j];
        float wl = (float)lut16_s8[pk & 0x0Fu];
        float wh = (float)lut16_s8[pk >> 4];
        acc0 += wl * x128[2 * j + 0];
        acc1 += wh * x128[2 * j + 1];
    }
    return (acc0 + acc1) * scale;
}

#if CLOVERD_X86 && defined(__AVX512F__) && defined(__AVX512BW__)
/*
 * AVX-512 fast path: unpacks all `64` packed bytes (`128` 4-bit weights) in a single `__m512i`
 * via `_mm512_shuffle_epi8` + `_mm512_fmadd_ps` FMA accumulation.
 */
static inline float cloverd_hg4_dot128_avx512(
    const uint8_t *packed64,
    const int8_t lut16_s8[16],
    float scale,
    const float *x128
) {
    const __m128i lut128 = _mm_loadu_si128((const __m128i *)lut16_s8);
    const __m512i lut512 = _mm512_broadcast_i32x4(lut128);
    const __m512i mask0f = _mm512_set1_epi8(0x0F);

    __m512i pk   = _mm512_loadu_si512((const void *)packed64);
    __m512i n_lo = _mm512_and_si512(pk, mask0f);
    __m512i n_hi = _mm512_and_si512(_mm512_srli_epi16(pk, 4), mask0f);

    __m512i w_lo = _mm512_shuffle_epi8(lut512, n_lo);
    __m512i w_hi = _mm512_shuffle_epi8(lut512, n_hi);

    /* Interleave lo/hi bytes so lane order matches `[w0_lo, w0_hi, w1_lo, w1_hi, ...]` */
    __m512i u0 = _mm512_unpacklo_epi8(w_lo, w_hi);
    __m512i u1 = _mm512_unpackhi_epi8(w_lo, w_hi);

    /* Note: unpacklo/hi operates within each 128-bit lane; process per 128-bit lane for exact index alignment */
    __m512 acc0 = _mm512_setzero_ps();
    __m512 acc1 = _mm512_setzero_ps();
    int8_t tmp_lo[64], tmp_hi[64];
    _mm512_storeu_si512((void *)tmp_lo, u0);
    _mm512_storeu_si512((void *)tmp_hi, u1);
    for (int lane128 = 0; lane128 < 4; lane128++) {
        const __m128i b_a = _mm_loadu_si128((const __m128i *)(tmp_lo + lane128 * 16));
        const __m128i b_b = _mm_loadu_si128((const __m128i *)(tmp_hi + lane128 * 16));
        __m512 wf_a = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(b_a));
        __m512 wf_b = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(b_b));
        __m512 xf_a = _mm512_loadu_ps(x128 + lane128 * 32 + 0);
        __m512 xf_b = _mm512_loadu_ps(x128 + lane128 * 32 + 16);
        acc0 = _mm512_fmadd_ps(wf_a, xf_a, acc0);
        acc1 = _mm512_fmadd_ps(wf_b, xf_b, acc1);
    }
    return _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1)) * scale;
}
#endif

#if CLOVERD_X86 && (defined(__AVX2__) || defined(__GNUC__) || defined(__clang__))
/*
 * AVX2 + FMA fast path: uses `__m256i` `_mm256_shuffle_epi8` (`vpshufb`) nibble LUT unpack
 * + `_mm256_fmadd_ps` across two 32-byte halves (`64` packed bytes = `128` 4-bit weights).
 */
CLOVERD_TARGET_AVX2 static inline float cloverd_hg4_dot128_avx2(
    const uint8_t *packed64,
    const int8_t lut16_s8[16],
    float scale,
    const float *x128
) {
    const __m128i lut128 = _mm_loadu_si128((const __m128i *)lut16_s8);
    const __m256i lut256 = _mm256_broadcastsi128_si256(lut128);
    const __m256i mask0f = _mm256_set1_epi8(0x0F);

    __m256 sum0 = _mm256_setzero_ps();
    __m256 sum1 = _mm256_setzero_ps();

    for (int half_idx = 0; half_idx < 2; half_idx++) {
        __m256i pk   = _mm256_loadu_si256((const __m256i *)(packed64 + half_idx * 32));
        __m256i n_lo = _mm256_and_si256(pk, mask0f);
        __m256i n_hi = _mm256_and_si256(_mm256_srli_epi16(pk, 4), mask0f);

        __m256i w_lo = _mm256_shuffle_epi8(lut256, n_lo);
        __m256i w_hi = _mm256_shuffle_epi8(lut256, n_hi);

        /* Interleave `[lo, hi]` within each 128-bit lane -> exact sequential `[2*j, 2*j+1]` order */
        __m128i lo_lane0 = _mm256_castsi256_si128(w_lo);
        __m128i hi_lane0 = _mm256_castsi256_si128(w_hi);
        __m128i lo_lane1 = _mm256_extracti128_si256(w_lo, 1);
        __m128i hi_lane1 = _mm256_extracti128_si256(w_hi, 1);

        __m128i p0 = _mm_unpacklo_epi8(lo_lane0, hi_lane0); /* weights 0..15 */
        __m128i p1 = _mm_unpackhi_epi8(lo_lane0, hi_lane0); /* weights 16..31 */
        __m128i p2 = _mm_unpacklo_epi8(lo_lane1, hi_lane1); /* weights 32..47 */
        __m128i p3 = _mm_unpackhi_epi8(lo_lane1, hi_lane1); /* weights 48..63 */

        const float *xb = x128 + half_idx * 64;

        sum0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(p0)),
                               _mm256_loadu_ps(xb + 0), sum0);
        sum1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(p0, 8))),
                               _mm256_loadu_ps(xb + 8), sum1);

        sum0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(p1)),
                               _mm256_loadu_ps(xb + 16), sum0);
        sum1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(p1, 8))),
                               _mm256_loadu_ps(xb + 24), sum1);

        sum0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(p2)),
                               _mm256_loadu_ps(xb + 32), sum0);
        sum1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(p2, 8))),
                               _mm256_loadu_ps(xb + 40), sum1);

        sum0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(p3)),
                               _mm256_loadu_ps(xb + 48), sum0);
        sum1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(p3, 8))),
                               _mm256_loadu_ps(xb + 56), sum1);
    }

    __m256 vsum = _mm256_add_ps(sum0, sum1);
    __m128 vlow = _mm256_castps256_ps128(vsum);
    __m128 vhi  = _mm256_extractf128_ps(vsum, 1);
    __m128 s128 = _mm_add_ps(vlow, vhi);
    __m128 shuf = _mm_movehdup_ps(s128);
    __m128 sums = _mm_add_ps(s128, shuf);
    shuf        = _mm_movehl_ps(shuf, sums);
    sums        = _mm_add_ss(sums, shuf);
    return _mm_cvtss_f32(sums) * scale;
}
#endif

/* Unified dispatch: AVX-512 -> AVX2 -> Scalar fallback */
static inline float cloverd_hg4_dot128_f32(
    const uint8_t *packed64,
    const int8_t lut16_s8[16],
    float scale,
    const float *x128
) {
#if CLOVERD_X86 && defined(__AVX512F__) && defined(__AVX512BW__)
    return cloverd_hg4_dot128_avx512(packed64, lut16_s8, scale, x128);
#elif CLOVERD_X86 && defined(__AVX2__)
    return cloverd_hg4_dot128_avx2(packed64, lut16_s8, scale, x128);
#elif CLOVERD_X86 && (defined(__GNUC__) || defined(__clang__))
    if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) {
        return cloverd_hg4_dot128_avx2(packed64, lut16_s8, scale, x128);
    }
    return cloverd_hg4_dot128_scalar(packed64, lut16_s8, scale, x128);
#else
    return cloverd_hg4_dot128_scalar(packed64, lut16_s8, scale, x128);
#endif
}

/* Unpack a 64-byte `HG4` block into 128 scaled FP32 floats (used by PLE & cold expert rows). */
static inline void cloverd_hg4_unpack128_f32(
    const uint8_t *packed64,
    const int8_t lut16_s8[16],
    float scale,
    float *out128
) {
#if CLOVERD_X86 && defined(__AVX2__)
    const __m128i lut128 = _mm_loadu_si128((const __m128i *)lut16_s8);
    const __m256i lut256 = _mm256_broadcastsi128_si256(lut128);
    const __m256i mask0f = _mm256_set1_epi8(0x0F);
    const __m256  vsc    = _mm256_set1_ps(scale);

    for (int half_idx = 0; half_idx < 2; half_idx++) {
        __m256i pk   = _mm256_loadu_si256((const __m256i *)(packed64 + half_idx * 32));
        __m256i w_lo = _mm256_shuffle_epi8(lut256, _mm256_and_si256(pk, mask0f));
        __m256i w_hi = _mm256_shuffle_epi8(lut256, _mm256_and_si256(_mm256_srli_epi16(pk, 4), mask0f));

        __m128i lo0 = _mm256_castsi256_si128(w_lo), hi0 = _mm256_castsi256_si128(w_hi);
        __m128i lo1 = _mm256_extracti128_si256(w_lo, 1), hi1 = _mm256_extracti128_si256(w_hi, 1);

        __m128i p[4] = {
            _mm_unpacklo_epi8(lo0, hi0),
            _mm_unpackhi_epi8(lo0, hi0),
            _mm_unpacklo_epi8(lo1, hi1),
            _mm_unpackhi_epi8(lo1, hi1)
        };
        float *dst = out128 + half_idx * 64;
        for (int q = 0; q < 4; q++) {
            _mm256_storeu_ps(dst + q * 16 + 0,
                             _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(p[q])), vsc));
            _mm256_storeu_ps(dst + q * 16 + 8,
                             _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(p[q], 8))), vsc));
        }
    }
#else
    for (int j = 0; j < 64; j++) {
        uint8_t pk = packed64[j];
        out128[2 * j + 0] = (float)lut16_s8[pk & 0x0Fu] * scale;
        out128[2 * j + 1] = (float)lut16_s8[pk >> 4]    * scale;
    }
#endif
}

#if CLOVERD_X86 && (defined(__AVX2__) || defined(__GNUC__) || defined(__clang__))
CLOVERD_TARGET_AVX2 static inline void cloverd_hg4_16r_tile_gemv_avx2(
    const uint8_t *tile1024,
    const uint16_t scales_fp16[16],
    const int8_t lut16_s8[16],
    const float *x128,
    float y16_accum[16]
) {
    float raw_acc[16];
    memset(raw_acc, 0, sizeof(raw_acc));

    const __m128i lut128 = _mm_loadu_si128((const __m128i *)lut16_s8);
    const __m256i lut256 = _mm256_broadcastsi128_si256(lut128);
    const __m256i mask0f = _mm256_set1_epi8(0x0F);

    for (int s = 0; s < 16; s++) {
        const uint8_t *sd = tile1024 + s * 64;
        const float   *xs = x128 + s * 8;
        __m256 vx_lo = _mm256_set_ps(xs[3], xs[2], xs[1], xs[0], xs[3], xs[2], xs[1], xs[0]);
        __m256 vx_hi = _mm256_set_ps(xs[7], xs[6], xs[5], xs[4], xs[7], xs[6], xs[5], xs[4]);

        for (int r_half = 0; r_half < 2; r_half++) {
            /* 8 rows x 4 packed bytes = 32 bytes */
            __m256i pk   = _mm256_loadu_si256((const __m256i *)(sd + r_half * 32));
            __m256i w_lo = _mm256_shuffle_epi8(lut256, _mm256_and_si256(pk, mask0f));
            __m256i w_hi = _mm256_shuffle_epi8(lut256, _mm256_and_si256(_mm256_srli_epi16(pk, 4), mask0f));

            __m128i lo_a = _mm256_castsi256_si128(w_lo);
            __m128i hi_a = _mm256_castsi256_si128(w_hi);
            __m128i lo_b = _mm256_extracti128_si256(w_lo, 1);
            __m128i hi_b = _mm256_extracti128_si256(w_hi, 1);

            /* Rows 0..1, 2..3, 4..5, 6..7 in pairs of 2x4 floats */
            __m256 p01 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo_a)), vx_lo);
            p01 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi_a)), vx_hi, p01);

            __m256 p23 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo_a, 8))), vx_lo);
            p23 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi_a, 8))), vx_hi, p23);

            __m256 p45 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo_b)), vx_lo);
            p45 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi_b)), vx_hi, p45);

            __m256 p67 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo_b, 8))), vx_lo);
            p67 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi_b, 8))), vx_hi, p67);

            float tmp[8];
            __m256 h0123 = _mm256_hadd_ps(p01, p23);
            __m256 h4567 = _mm256_hadd_ps(p45, p67);
            _mm256_storeu_ps(tmp, _mm256_hadd_ps(h0123, h4567));
            int rb = r_half * 8;
            raw_acc[rb + 0] += tmp[0];
            raw_acc[rb + 1] += tmp[4];
            raw_acc[rb + 2] += tmp[1];
            raw_acc[rb + 3] += tmp[5];
            raw_acc[rb + 4] += tmp[2];
            raw_acc[rb + 5] += tmp[6];
            raw_acc[rb + 6] += tmp[3];
            raw_acc[rb + 7] += tmp[7];
        }
    }
    for (int r = 0; r < 16; r++) {
        y16_accum[r] += raw_acc[r] * cloverd_fp16_to_f32(scales_fp16[r]);
    }
}
#endif

/*
 * Interleaved `HG4-16R` `16 x 128` tile GEMV (`1024 B` tile layout from `qwen4_35b_hg4_engine.c`):
 *   `tile1024`: 16 sub-blocks `s=0..15` x 16 rows `r=0..15` x 4 packed bytes (`lo=j, hi=4+j`).
 *   Accumulates `y16[r] += W_tile[r, :] . x128[:]` using `_mm256_shuffle_epi8` + FMA!
 */
static inline void cloverd_hg4_16r_tile_gemv(
    const uint8_t *tile1024,
    const uint16_t scales_fp16[16],
    const int8_t lut16_s8[16],
    const float *x128,
    float y16_accum[16]
) {
#if CLOVERD_X86 && defined(__AVX2__)
    cloverd_hg4_16r_tile_gemv_avx2(tile1024, scales_fp16, lut16_s8, x128, y16_accum);
    return;
#elif CLOVERD_X86 && (defined(__GNUC__) || defined(__clang__))
    if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) {
        cloverd_hg4_16r_tile_gemv_avx2(tile1024, scales_fp16, lut16_s8, x128, y16_accum);
        return;
    }
#endif
    float raw_acc[16];
    memset(raw_acc, 0, sizeof(raw_acc));
    for (int s = 0; s < 16; s++) {
        const uint8_t *sd = tile1024 + s * 64;
        const float   *xs = x128 + s * 8;
        for (int r = 0; r < 16; r++) {
            const uint8_t *sr = sd + r * 4;
            for (int j = 0; j < 4; j++) {
                uint8_t pk = sr[j];
                raw_acc[r] += (float)lut16_s8[pk & 0x0Fu] * xs[j]
                            + (float)lut16_s8[pk >> 4]    * xs[4 + j];
            }
        }
    }
    for (int r = 0; r < 16; r++) {
        y16_accum[r] += raw_acc[r] * cloverd_fp16_to_f32(scales_fp16[r]);
    }
}

/* Fast CPU argmax fallback when running without CUDA */
static inline int32_t cloverd_cpu_argmax_f32(const float *logits, int n) {
    if (!logits || n <= 0) return 0;
    int32_t best_idx = 0;
    float   best_val = logits[0];
    for (int i = 1; i < n; i++) {
        if (logits[i] > best_val) {
            best_val = logits[i];
            best_idx = i;
        }
    }
    return best_idx;
}

#ifdef __cplusplus
}
#endif

#endif /* CLOVERD_AVX_UNPACK_H */
