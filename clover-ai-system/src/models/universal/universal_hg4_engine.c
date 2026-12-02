/*
 * Clover Native C11 + CUDA Universal `HG4-16R` / `HG2-16R` Inference Engine (`universal_hg4_engine.c`)
 *
 * 100% Clover-native C11 SIMD (`AVX-512 VNNI+VBMI` -> `AVX2+FMA` -> `ARM64 NEON` -> `Scalar`) +
 * `libhg_cuda_accel.so` (`hg_cuda_hook.h` multi-GPU VRAM offload) — ZERO `llama.cpp`, ZERO `vLLM`,
 * ZERO `PyTorch`, ZERO `transformers`, ZERO `bitsandbytes`.
 *
 * Executes any Hugging Face Transformer or MoE checkpoint converted via `convert_to_hg.py`:
 *   - Llama / Llama-3.x / Mistral / Qwen2 / Qwen2.5 / Qwen3 (with per-head `q_norm` & `k_norm`) /
 *     DeepSeek-R1-Distill / Goedel-Prover-V2 / Yi / SmolLM / OLMo / StarCoder2
 *   - Gemma-2 / Gemma-3 (`(1+w)` RMSNorm, `sqrt(D)` embed scale, GeGLU, 4-norm sandwich, softcapping)
 *   - Phi-3 / Phi-4 (fused `qkv_proj` + fused `gate_up_proj` SwiGLU)
 *   - Qwen2-MoE / Qwen3-MoE / Mixtral (`HG4-16R` hot + `HG2-16R` cold routed experts + shared expert)
 */
#ifndef _WIN32
#define _GNU_SOURCE
#endif
#include <math.h>
#include <omp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#include <cpuid.h>
#define UHG_X86 1
#define UHG_ARM64 0
#define UHG_TGT_AVX2 __attribute__((target("avx2,fma,f16c")))
#elif defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#define UHG_X86 0
#define UHG_ARM64 1
#define UHG_TGT_AVX2
#else
#define UHG_X86 0
#define UHG_ARM64 0
#define UHG_TGT_AVX2
#endif

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#define UHG_API __declspec(dllexport)
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#define UHG_API __attribute__((visibility("default")))
#endif

#include "../hg_cuda_hook.h"

static inline uint16_t f32_to_bf16(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    if ((u & 0x7FFFFFFFu) < 0x7F800000u) u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

static inline float bf16_to_f32(uint16_t b) {
    uint32_t u = ((uint32_t)b) << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static inline float fp16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t u;
    if (exp == 0) {
        if (mant == 0) u = sign;
        else {
            exp = 1;
            while ((mant & 0x0400u) == 0) { mant <<= 1; exp--; }
            mant &= 0x03FFu;
            u = sign | ((exp + 112u) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        u = sign | 0x7F800000u | (mant << 13);
    } else {
        u = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f;
    memcpy(&f, &u, 4);
    return f;
}

typedef struct {
    void  *ptr;
    size_t size;
#ifdef _WIN32
    HANDLE hFile, hMap;
#else
    int fd;
#endif
} uhg_mmap_t;

static int uhg_mmap_open(const char *path, uhg_mmap_t *m) {
    memset(m, 0, sizeof(*m));
#ifdef _WIN32
    m->hFile = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
    if (m->hFile == INVALID_HANDLE_VALUE) return -1;
    LARGE_INTEGER sz;
    if (!GetFileSizeEx(m->hFile, &sz)) { CloseHandle(m->hFile); return -1; }
    m->size = (size_t)sz.QuadPart;
    m->hMap = CreateFileMappingA(m->hFile, NULL, PAGE_READONLY, 0, 0, NULL);
    if (!m->hMap) { CloseHandle(m->hFile); return -1; }
    m->ptr = MapViewOfFile(m->hMap, FILE_MAP_READ, 0, 0, 0);
    if (!m->ptr) { CloseHandle(m->hMap); CloseHandle(m->hFile); return -1; }
    return 0;
#else
    m->fd = open(path, O_RDONLY);
    if (m->fd < 0) return -1;
    struct stat st;
    if (fstat(m->fd, &st) != 0) { close(m->fd); return -1; }
    m->size = (size_t)st.st_size;
    m->ptr = mmap(NULL, m->size, PROT_READ, MAP_PRIVATE, m->fd, 0);
    if (m->ptr == MAP_FAILED) { m->ptr = NULL; close(m->fd); return -1; }
#ifdef MADV_HUGEPAGE
    if (m->size >= (2u << 20)) madvise(m->ptr, m->size, MADV_HUGEPAGE);
#endif
    return 0;
#endif
}

static void uhg_mmap_close(uhg_mmap_t *m) {
    if (!m || !m->ptr) return;
#ifdef _WIN32
    UnmapViewOfFile(m->ptr);
    if (m->hMap) CloseHandle(m->hMap);
    if (m->hFile != INVALID_HANDLE_VALUE) CloseHandle(m->hFile);
#else
    munmap(m->ptr, m->size);
    if (m->fd >= 0) close(m->fd);
#endif
    memset(m, 0, sizeof(*m));
}

typedef struct {
    int            present;
    uhg_mmap_t     mf;
    uint32_t       r_orig, k_orig, r_pad, k_pad, bits;
    const float    *pre_diag;
    const uint16_t *scales_fp16;
    const uint8_t  *tiles;
} uhg_mat_t;

static int open_hg_blob_file(const char *base_dir, const char *rel_path, uhg_mat_t *m) {
    memset(m, 0, sizeof(*m));
    if (!rel_path || !rel_path[0]) return 0;
    char full[1024];
    snprintf(full, sizeof(full), "%s/%s", base_dir, rel_path);
    if (uhg_mmap_open(full, &m->mf) != 0) return -1;
    if (m->mf.size < 20) { uhg_mmap_close(&m->mf); return -2; }
    const uint8_t *p = (const uint8_t *)m->mf.ptr;
    if (memcmp(p, "HG4R", 4) == 0) m->bits = 4;
    else if (memcmp(p, "HG2R", 4) == 0) m->bits = 2;
    else { uhg_mmap_close(&m->mf); return -3; }
    memcpy(&m->r_orig, p + 4, 4);
    memcpy(&m->k_orig, p + 8, 4);
    memcpy(&m->r_pad,  p + 12, 4);
    memcpy(&m->k_pad,  p + 16, 4);
    if (m->r_orig == 0 || m->k_orig == 0 || m->r_orig > m->r_pad || m->k_orig > m->k_pad ||
        (m->r_pad & 15u) != 0 || (m->k_pad & 127u) != 0 || m->r_pad > (1u << 24) || m->k_pad > (1u << 20)) {
        uhg_mmap_close(&m->mf);
        return -4;
    }
    size_t nb = (size_t)(m->k_pad / 128u);
    size_t bstride = (m->bits == 2u) ? 512u : 1024u;
    size_t need_sz = 20u + (size_t)m->k_pad * 4u + (size_t)m->r_pad * nb * 2u + (size_t)(m->r_pad / 16u) * nb * bstride;
    if (need_sz > m->mf.size) {
        uhg_mmap_close(&m->mf);
        return -5;
    }
    size_t off = 20;
    m->pre_diag = (const float *)(p + off);
    off += (size_t)m->k_pad * 4u;
    m->scales_fp16 = (const uint16_t *)(p + off);
    off += (size_t)m->r_pad * nb * 2u;
    m->tiles = p + off;
    m->present = 1;
    return 0;
}

typedef struct {
    uhg_mat_t gate, up, down, gate_up;
} uhg_expert_t;

typedef struct {
    const float *in_norm;
    const float *post_attn_norm; /* post_attention_layernorm (standard pre-MLP norm, or Gemma2 post-attn norm) */
    const float *pre_ffn_norm;   /* Gemma2/3 explicit pre_feedforward_layernorm (NULL if standard) */
    const float *post_ffn_norm;  /* Gemma2/3 explicit post_feedforward_layernorm (NULL if standard) */
    const float *q_bias, *k_bias, *v_bias, *o_bias;
    const float *q_norm, *k_norm;
    int          q_norm_per_head; /* 1 = [head_dim], 0 = [n_heads * head_dim] */

    uhg_mat_t q_proj, k_proj, v_proj, qkv_proj, o_proj;

    /* Dense FFN (when n_experts == 0) */
    uhg_mat_t gate_proj, up_proj, gate_up_proj, down_proj;

    /* MoE FFN (when n_experts > 0) */
    const float  *router_w;       /* [n_experts * d_model] FP32 */
    const float  *router_bias;    /* optional [n_experts] FP32 */
    const float  *shared_gate_w;  /* optional [d_model] FP32 scalar sigmoid gate */
    uhg_expert_t *experts;        /* [n_experts] */
    uhg_expert_t  shared_exp;

    /* Stateful BF16 KV cache: [max_seq * n_kv_heads * head_dim] */
    uint16_t *k_cache;
    uint16_t *v_cache;
} uhg_layer_t;

static const int8_t  UHG_LUT16_S8[16] = {-127,-96,-75,-58,-44,-31,-18,-6,6,18,31,44,58,75,96,127};
static const int8_t  UHG_LUT4_S8[4]   = {-127,-38,38,127};

static struct {
    int   ready;
    int   isa_tier;
    void *gpu_ctx;
    int   max_seq;
    int   cache_len;

    uint32_t n_layers, d_model, ffn_dim, vocab_size;
    uint32_t n_heads, n_kv_heads, head_dim, rot_dim;
    uint32_t rope_style, act_kind, norm_add_one, tie_word_embeddings;
    uint32_t n_experts, moe_top_k, moe_ffn_dim, norm_topk_prob;
    uint32_t has_shared_expert, shared_ffn_dim, has_gemma2_4norms;

    float rms_eps, embed_scale, routed_scaling_factor;
    float attn_softcap, final_softcap, attn_scale;

    uhg_mmap_t   w1d_mf;
    const float *inv_freq;
    const float *final_norm;
    const float *lm_head_bias;

    uhg_mat_t    embed_tokens;
    uhg_mat_t    lm_head;
    uhg_layer_t *layers;

    /* Scratch buffers */
    size_t   scr_tok_cap;
    size_t   max_k_pad, max_r_pad;
    float   *scr_xpad;
    int8_t  *scr_xq;
    float   *scr_xsc;
    float   *scr_ypad;
} g_uhg;

static int detect_uhg_isa(void) {
#if UHG_X86
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") && __builtin_cpu_supports("f16c")) {
        return 1;
    }
#elif UHG_ARM64
    return 2;
#endif
    return 0;
}

UHG_API int uhg_is_gpu_resident(void) {
    return (g_uhg.ready && g_uhg.gpu_ctx != NULL) ? 1 : 0;
}

UHG_API const char *uhg_isa_name(void) {
    if (g_uhg.ready && g_uhg.gpu_ctx != NULL) {
        return "Clover Native C11 100%-GPU-Resident CUDA/ROCm HG4/HG2-16R Universal Engine";
    }
    int t = g_uhg.ready ? g_uhg.isa_tier : detect_uhg_isa();
    if (t == 2) return "Clover Native C11 ARM64 NEON + CUDA/ROCm HG4/HG2-16R Universal Engine";
    if (t >= 1) return "Clover Native C11 AVX2+FMA + CUDA/ROCm HG4/HG2-16R Universal Engine";
    return "Clover Native C11 Scalar + CUDA/ROCm HG4/HG2-16R Universal Engine";
}

static void fwht128_1block(float *v) {
    const float inv_sqrt128 = 0.08838834764831845f;
    for (int h = 1; h < 128; h <<= 1) {
        for (int j = 0; j < 128; j += (h << 1)) {
            for (int k = 0; k < h; k++) {
                float a = v[j + k], b = v[j + h + k];
                v[j + k] = a + b;
                v[j + h + k] = a - b;
            }
        }
    }
    for (int i = 0; i < 128; i++) v[i] *= inv_sqrt128;
}

static void uhg_rot_quant_scalar(
    const float *x, const float *pre_diag, int T, int K_orig, int K_pad,
    int8_t *out_xq, float *out_xsc
) {
    const int nb = K_pad / 128;
    const float scale_c = 0.08838834764831845f / 127.0f;
    #pragma omp parallel for schedule(static) if (T >= 4)
    for (int t = 0; t < T; t++) {
        const float *xt = x + (size_t)t * K_orig;
        int8_t *xqt = out_xq + (size_t)t * K_pad;
        float  *xst = out_xsc + (size_t)t * nb;
        for (int b = 0; b < nb; b++) {
            float prod[128];
            const float *pd = pre_diag + b * 128;
            float max_abs = 0.0f;
            for (int i = 0; i < 128; i++) {
                int col = b * 128 + i;
                float xv = (col < K_orig) ? xt[col] : 0.0f;
                float p = xv * pd[i];
                prod[i] = p;
                float ap = fabsf(p);
                if (ap > max_abs) max_abs = ap;
            }
            int8_t *qd = xqt + b * 128;
            if (max_abs < 1e-12f) {
                xst[b] = 0.0f;
                memset(qd, 0, 128);
                continue;
            }
            float in_sc = max_abs * (1.0f / 2048.0f);
            float inv_in = 2048.0f / max_abs;
            int32_t rot[128];
            for (int i = 0; i < 128; i++) {
                float v = prod[i] * inv_in;
                if (v > 2048.0f) v = 2048.0f;
                if (v < -2048.0f) v = -2048.0f;
                rot[i] = (int32_t)rint((double)v);
            }
            for (int h = 1; h < 128; h <<= 1) {
                for (int j = 0; j < 128; j += (h << 1)) {
                    for (int k = 0; k < h; k++) {
                        int32_t a = rot[j + k], bv = rot[j + h + k];
                        rot[j + k] = a + bv;
                        rot[j + h + k] = a - bv;
                    }
                }
            }
            int32_t max_rot = 0;
            for (int i = 0; i < 128; i++) {
                int32_t ar = rot[i] < 0 ? -rot[i] : rot[i];
                if (ar > max_rot) max_rot = ar;
            }
            if (max_rot == 0) {
                xst[b] = 0.0f;
                memset(qd, 0, 128);
            } else {
                xst[b] = (in_sc * (float)max_rot) * scale_c;
                float inv_rot = 127.0f / (float)max_rot;
                for (int i = 0; i < 128; i++) {
                    float qf = (float)rot[i] * inv_rot;
                    if (qf > 127.0f) qf = 127.0f;
                    if (qf < -127.0f) qf = -127.0f;
                    qd[i] = (int8_t)rint((double)qf);
                }
            }
        }
    }
}

#if UHG_X86
UHG_TGT_AVX2 static void uhg_group16_avx2_4b(
    const uhg_mat_t *M, const int8_t *X_q, const float *X_sc, float *Y_pad, int T, int rg
) {
    const int R_pad = (int)M->r_pad, K_pad = (int)M->k_pad, nb = K_pad / 128;
    const uint8_t *wt = M->tiles + (size_t)rg * (size_t)nb * 1024u;
    const uint16_t *wsc = M->scales_fp16 + (size_t)rg * (size_t)nb * 16u;
    const __m256i vlut   = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)UHG_LUT16_S8));
    const __m256i m0f    = _mm256_set1_epi8(0x0F);
    const __m256i ones16 = _mm256_set1_epi16(1);

    for (int t0 = 0; t0 < T; t0 += 4) {
        int tblk = (t0 + 4 <= T) ? 4 : (T - t0);
        __m256 vs0[4], vs1[4];
        for (int ti = 0; ti < tblk; ti++) { vs0[ti] = _mm256_setzero_ps(); vs1[ti] = _mm256_setzero_ps(); }

        for (int b = 0; b < nb; b++) {
            const uint8_t *wb = wt + (size_t)b * 1024u;
            __m256 vws0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(wsc + b * 16 + 0)));
            __m256 vws1 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(wsc + b * 16 + 8)));
            __m256i a0[4], a1[4];
            for (int ti = 0; ti < tblk; ti++) { a0[ti] = _mm256_setzero_si256(); a1[ti] = _mm256_setzero_si256(); }

            for (int s = 0; s < 16; s++) {
                __m256i pk0 = _mm256_loadu_si256((const __m256i *)(wb + s * 64 + 0));
                __m256i pk1 = _mm256_loadu_si256((const __m256i *)(wb + s * 64 + 32));
                __m256i w0_lo = _mm256_shuffle_epi8(vlut, _mm256_and_si256(pk0, m0f));
                __m256i w0_hi = _mm256_shuffle_epi8(vlut, _mm256_and_si256(_mm256_srli_epi16(pk0, 4), m0f));
                __m256i w1_lo = _mm256_shuffle_epi8(vlut, _mm256_and_si256(pk1, m0f));
                __m256i w1_hi = _mm256_shuffle_epi8(vlut, _mm256_and_si256(_mm256_srli_epi16(pk1, 4), m0f));
                __m256i aw0_lo = _mm256_abs_epi8(w0_lo), aw0_hi = _mm256_abs_epi8(w0_hi);
                __m256i aw1_lo = _mm256_abs_epi8(w1_lo), aw1_hi = _mm256_abs_epi8(w1_hi);
                for (int ti = 0; ti < tblk; ti++) {
                    const int32_t *xp = (const int32_t *)(X_q + (size_t)(t0 + ti) * K_pad + b * 128);
                    __m256i xb0 = _mm256_set1_epi32(xp[2 * s + 0]);
                    __m256i xb1 = _mm256_set1_epi32(xp[2 * s + 1]);
                    __m256i p00 = _mm256_maddubs_epi16(aw0_lo, _mm256_sign_epi8(xb0, w0_lo));
                    __m256i p01 = _mm256_maddubs_epi16(aw0_hi, _mm256_sign_epi8(xb1, w0_hi));
                    __m256i p10 = _mm256_maddubs_epi16(aw1_lo, _mm256_sign_epi8(xb0, w1_lo));
                    __m256i p11 = _mm256_maddubs_epi16(aw1_hi, _mm256_sign_epi8(xb1, w1_hi));
                    a0[ti] = _mm256_add_epi32(a0[ti], _mm256_add_epi32(_mm256_madd_epi16(p00, ones16), _mm256_madd_epi16(p01, ones16)));
                    a1[ti] = _mm256_add_epi32(a1[ti], _mm256_add_epi32(_mm256_madd_epi16(p10, ones16), _mm256_madd_epi16(p11, ones16)));
                }
            }
            for (int ti = 0; ti < tblk; ti++) {
                int ta = t0 + ti;
                __m256 vxsc = _mm256_set1_ps(X_sc[(size_t)ta * nb + b]);
                vs0[ti] = _mm256_add_ps(vs0[ti], _mm256_mul_ps(_mm256_cvtepi32_ps(a0[ti]), _mm256_mul_ps(vws0, vxsc)));
                vs1[ti] = _mm256_add_ps(vs1[ti], _mm256_mul_ps(_mm256_cvtepi32_ps(a1[ti]), _mm256_mul_ps(vws1, vxsc)));
            }
        }
        for (int ti = 0; ti < tblk; ti++) {
            float *yt = Y_pad + (size_t)(t0 + ti) * R_pad + rg * 16;
            _mm256_storeu_ps(yt + 0, vs0[ti]);
            _mm256_storeu_ps(yt + 8, vs1[ti]);
        }
    }
}
#elif UHG_ARM64
static void uhg_group16_neon_4b(
    const uhg_mat_t *M, const int8_t *X_q, const float *X_sc, float *Y_pad, int T, int rg
) {
    const int R_pad = (int)M->r_pad, K_pad = (int)M->k_pad, nb = K_pad / 128;
    const uint8_t *wt = M->tiles + (size_t)rg * (size_t)nb * 1024u;
    const uint16_t *wsc = M->scales_fp16 + (size_t)rg * (size_t)nb * 16u;
    const int8x16_t vlut = vld1q_s8(UHG_LUT16_S8);
    const uint8x16_t m0f = vdupq_n_u8(0x0F);

    for (int t = 0; t < T; t++) {
        float vs[16] = {0};
        const int32_t *xp = (const int32_t *)(X_q + (size_t)t * K_pad);
        for (int b = 0; b < nb; b++) {
            const uint8_t *wb = wt + (size_t)b * 1024u;
            int32x4_t acc[4] = {vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0)};
            for (int s = 0; s < 16; s++) {
                int8x16_t xlo = vreinterpretq_s8_s32(vdupq_n_s32(xp[b * 32 + 2 * s + 0]));
                int8x16_t xhi = vreinterpretq_s8_s32(vdupq_n_s32(xp[b * 32 + 2 * s + 1]));
                for (int qg = 0; qg < 4; qg++) {
                    uint8x16_t pk = vld1q_u8(wb + s * 64 + qg * 16);
                    int8x16_t wlo = vqtbl1q_s8(vlut, vandq_u8(pk, m0f));
                    int8x16_t whi = vqtbl1q_s8(vlut, vshrq_n_u8(pk, 4));
                    int16x8_t p0 = vmull_s8(vget_low_s8(wlo), vget_low_s8(xlo));
                    p0 = vmlal_s8(p0, vget_low_s8(whi), vget_low_s8(xhi));
                    int16x8_t p1 = vmull_s8(vget_high_s8(wlo), vget_high_s8(xlo));
                    p1 = vmlal_s8(p1, vget_high_s8(whi), vget_high_s8(xhi));
                    int32x4_t s0 = vpaddlq_s16(p0);
                    int32x4_t s1 = vpaddlq_s16(p1);
                    acc[qg] = vaddq_s32(acc[qg], vpaddq_s32(s0, s1));
                }
            }
            float xsc = X_sc[(size_t)t * nb + b];
            int32_t a16[16];
            vst1q_s32(a16 + 0,  acc[0]);
            vst1q_s32(a16 + 4,  acc[1]);
            vst1q_s32(a16 + 8,  acc[2]);
            vst1q_s32(a16 + 12, acc[3]);
            for (int r = 0; r < 16; r++) {
                vs[r] += (float)a16[r] * (fp16_to_f32(wsc[b * 16 + r]) * xsc);
            }
        }
        memcpy(Y_pad + (size_t)t * R_pad + rg * 16, vs, 16 * sizeof(float));
    }
}
#endif

static void uhg_group16_scalar(
    const uhg_mat_t *M, const int8_t *X_q, const float *X_sc, float *Y_pad, int T, int rg
) {
    const int R_pad = (int)M->r_pad, K_pad = (int)M->k_pad, nb = K_pad / 128;
    const size_t bstride = (M->bits == 2) ? 512u : 1024u;
    const uint8_t *wt = M->tiles + (size_t)rg * (size_t)nb * bstride;
    const uint16_t *wsc = M->scales_fp16 + (size_t)rg * (size_t)nb * 16u;

    for (int t = 0; t < T; t++) {
        float vs[16] = {0};
        const int8_t *xqt = X_q + (size_t)t * K_pad;
        for (int b = 0; b < nb; b++) {
            const uint8_t *wb = wt + (size_t)b * bstride;
            const int8_t *xqb = xqt + b * 128;
            int32_t acc[16] = {0};
            if (M->bits == 4) {
                for (int s = 0; s < 16; s++) {
                    const uint8_t *ws = wb + s * 64;
                    for (int r = 0; r < 16; r++) {
                        for (int j = 0; j < 4; j++) {
                            uint8_t pk = ws[r * 4 + j];
                            acc[r] += (int32_t)UHG_LUT16_S8[pk & 0x0F] * (int32_t)xqb[s * 8 + j]
                                    + (int32_t)UHG_LUT16_S8[pk >> 4]   * (int32_t)xqb[s * 8 + 4 + j];
                        }
                    }
                }
            } else {
                for (int s = 0; s < 8; s++) {
                    const uint8_t *ws = wb + s * 64;
                    for (int r = 0; r < 16; r++) {
                        for (int j = 0; j < 4; j++) {
                            uint8_t pk = ws[r * 4 + j];
                            acc[r] += (int32_t)UHG_LUT4_S8[(pk >> 0) & 3] * (int32_t)xqb[s * 16 + j]
                                    + (int32_t)UHG_LUT4_S8[(pk >> 2) & 3] * (int32_t)xqb[s * 16 + 4 + j]
                                    + (int32_t)UHG_LUT4_S8[(pk >> 4) & 3] * (int32_t)xqb[s * 16 + 8 + j]
                                    + (int32_t)UHG_LUT4_S8[(pk >> 6) & 3] * (int32_t)xqb[s * 16 + 12 + j];
                        }
                    }
                }
            }
            float xsc = X_sc[(size_t)t * nb + b];
            for (int r = 0; r < 16; r++) {
                vs[r] += (float)acc[r] * (fp16_to_f32(wsc[b * 16 + r]) * xsc);
            }
        }
        memcpy(Y_pad + (size_t)t * R_pad + rg * 16, vs, 16 * sizeof(float));
    }
}

static void ensure_scratch(int T) {
    if ((size_t)T <= g_uhg.scr_tok_cap) return;
    size_t nc = (size_t)T < 64 ? 64 : (size_t)T * 2;
    size_t max_nb = g_uhg.max_k_pad / 128u;
    free(g_uhg.scr_xq);
    free(g_uhg.scr_xsc);
    free(g_uhg.scr_ypad);
    g_uhg.scr_xq   = (int8_t *)malloc(nc * g_uhg.max_k_pad);
    g_uhg.scr_xsc  = (float *)malloc(nc * max_nb * sizeof(float));
    g_uhg.scr_ypad = (float *)malloc(nc * g_uhg.max_r_pad * sizeof(float));
    g_uhg.scr_tok_cap = nc;
}

static void uhg_linear(const uhg_mat_t *M, const float *X, const float *bias, float *Y, int T, int use_omp) {
    ensure_scratch(T);
    uhg_rot_quant_scalar(X, M->pre_diag, T, (int)M->k_orig, (int)M->k_pad, g_uhg.scr_xq, g_uhg.scr_xsc);
    float *y_dst = (M->r_orig == M->r_pad) ? Y : g_uhg.scr_ypad;
    if (!hg_cuda_dispatch_matmul(
            M->tiles, M->scales_fp16, M->r_pad, M->k_pad, M->bits,
            g_uhg.scr_xq, g_uhg.scr_xsc, y_dst, T, 0)) {
        int n_rg = (int)(M->r_pad / 16u);
        #pragma omp parallel for schedule(static) if (use_omp && n_rg >= 8)
        for (int rg = 0; rg < n_rg; rg++) {
#if UHG_X86
            if (g_uhg.isa_tier >= 1 && M->bits == 4) {
                uhg_group16_avx2_4b(M, g_uhg.scr_xq, g_uhg.scr_xsc, y_dst, T, rg);
                continue;
            }
#elif UHG_ARM64
            if (M->bits == 4) {
                uhg_group16_neon_4b(M, g_uhg.scr_xq, g_uhg.scr_xsc, y_dst, T, rg);
                continue;
            }
#endif
            uhg_group16_scalar(M, g_uhg.scr_xq, g_uhg.scr_xsc, y_dst, T, rg);
        }
    }
    if (M->r_orig != M->r_pad) {
        for (int t = 0; t < T; t++) {
            memcpy(Y + (size_t)t * M->r_orig, y_dst + (size_t)t * M->r_pad, M->r_orig * sizeof(float));
        }
    }
    if (bias) {
        for (int t = 0; t < T; t++) {
            float *yt = Y + (size_t)t * M->r_orig;
            for (uint32_t r = 0; r < M->r_orig; r++) yt[r] += bias[r];
        }
    }
}

static void uhg_embed_lookup(const int32_t *ids, int T, float *out_x) {
    const uhg_mat_t *E = &g_uhg.embed_tokens;
    const int nb = (int)(E->k_pad / 128u);
    const size_t bstride = (E->bits == 2) ? 512u : 1024u;
    const uint32_t D = g_uhg.d_model;
    const float esc = g_uhg.embed_scale;

    #pragma omp parallel for schedule(static) if (T >= 8)
    for (int t = 0; t < T; t++) {
        uint32_t id = (uint32_t)ids[t];
        if (id >= E->r_orig) id = 0;
        uint32_t rg = id >> 4;
        uint32_t r  = id & 15u;
        float *dst = out_x + (size_t)t * D;
        const uint8_t  *wt  = E->tiles + (size_t)rg * (size_t)nb * bstride;
        const uint16_t *wsc = E->scales_fp16 + (size_t)rg * (size_t)nb * 16u;

        for (int b = 0; b < nb; b++) {
            float blk[128];
            const uint8_t *wb = wt + (size_t)b * bstride;
            float sc = fp16_to_f32(wsc[b * 16 + r]);
            if (E->bits == 4) {
                for (int s = 0; s < 16; s++) {
                    const uint8_t *ws = wb + s * 64 + r * 4;
                    for (int j = 0; j < 4; j++) {
                        uint8_t pk = ws[j];
                        blk[s * 8 + j]     = (float)UHG_LUT16_S8[pk & 0x0F] * sc;
                        blk[s * 8 + 4 + j] = (float)UHG_LUT16_S8[pk >> 4]   * sc;
                    }
                }
            } else {
                for (int s = 0; s < 8; s++) {
                    const uint8_t *ws = wb + s * 64 + r * 4;
                    for (int j = 0; j < 4; j++) {
                        uint8_t pk = ws[j];
                        blk[s * 16 + j]      = (float)UHG_LUT4_S8[(pk >> 0) & 3] * sc;
                        blk[s * 16 + 4 + j]  = (float)UHG_LUT4_S8[(pk >> 2) & 3] * sc;
                        blk[s * 16 + 8 + j]  = (float)UHG_LUT4_S8[(pk >> 4) & 3] * sc;
                        blk[s * 16 + 12 + j] = (float)UHG_LUT4_S8[(pk >> 6) & 3] * sc;
                    }
                }
            }
            fwht128_1block(blk);
            uint32_t base_k = (uint32_t)b * 128u;
            uint32_t lim = (base_k + 128u <= D) ? 128u : (D - base_k);
            for (uint32_t i = 0; i < lim; i++) {
                dst[base_k + i] = (blk[i] * E->pre_diag[base_k + i]) * esc;
            }
        }
    }
}

static void rmsnorm_rows(const float *x, const float *w, float *out, int T, int D, float eps, int add_one) {
    #pragma omp parallel for schedule(static) if (T >= 8)
    for (int t = 0; t < T; t++) {
        const float *xt = x + (size_t)t * D;
        float *ot = out + (size_t)t * D;
        double ss = 0.0;
        for (int i = 0; i < D; i++) ss += (double)xt[i] * (double)xt[i];
        float inv = 1.0f / sqrtf((float)(ss / (double)D) + eps);
        if (add_one) {
            for (int i = 0; i < D; i++) ot[i] = (xt[i] * inv) * (1.0f + w[i]);
        } else {
            for (int i = 0; i < D; i++) ot[i] = (xt[i] * inv) * w[i];
        }
    }
}

static inline float act_fn(float x, uint32_t kind) {
    if (kind == 1u) {
        /* GELU_tanh (Gemma-2 / Gemma-3) */
        const float c = 0.7978845608028654f;
        return 0.5f * x * (1.0f + tanhf(c * (x + 0.044715f * x * x * x)));
    }
    /* SiLU (SwiGLU) */
    return x / (1.0f + expf(-x));
}

static void apply_rope_and_qknorm(
    float *vec, int T, int base_pos, int n_h, int hd, int rot_dim,
    const float *norm_w, int norm_per_head, float eps, int norm_add_one
) {
    int half = rot_dim / 2;
    for (int t = 0; t < T; t++) {
        float *vt = vec + (size_t)t * n_h * hd;
        if (norm_w) {
            if (norm_per_head) {
                for (int h = 0; h < n_h; h++) {
                    rmsnorm_rows(vt + h * hd, norm_w, vt + h * hd, 1, hd, eps, norm_add_one);
                }
            } else {
                rmsnorm_rows(vt, norm_w, vt, 1, n_h * hd, eps, norm_add_one);
            }
        }
        float pos = (float)(base_pos + t);
        for (int h = 0; h < n_h; h++) {
            float *vh = vt + h * hd;
            if (g_uhg.rope_style == 0) {
                for (int i = 0; i < half; i++) {
                    float ang = pos * g_uhg.inv_freq[i];
                    float cs = cosf(ang), sn = sinf(ang);
                    float x0 = vh[i], x1 = vh[i + half];
                    vh[i]        = x0 * cs - x1 * sn;
                    vh[i + half] = x1 * cs + x0 * sn;
                }
            } else {
                for (int i = 0; i < half; i++) {
                    float ang = pos * g_uhg.inv_freq[i];
                    float cs = cosf(ang), sn = sinf(ang);
                    float x0 = vh[2 * i], x1 = vh[2 * i + 1];
                    vh[2 * i]     = x0 * cs - x1 * sn;
                    vh[2 * i + 1] = x1 * cs + x0 * sn;
                }
            }
        }
    }
}

static void run_expert_mlp(const uhg_expert_t *ex, const float *x_in, float *y_out, int T, uint32_t ffn_d, int use_omp) {
    float *gate_buf = (float *)malloc((size_t)T * ffn_d * 2u * sizeof(float));
    float *up_buf   = gate_buf + (size_t)T * ffn_d;
    if (ex->gate_up.present) {
        float *gu = (float *)malloc((size_t)T * ffn_d * 2u * sizeof(float));
        uhg_linear(&ex->gate_up, x_in, NULL, gu, T, use_omp);
        for (int t = 0; t < T; t++) {
            const float *src = gu + (size_t)t * ffn_d * 2u;
            float *gt = gate_buf + (size_t)t * ffn_d;
            for (uint32_t i = 0; i < ffn_d; i++) {
                gt[i] = act_fn(src[i], g_uhg.act_kind) * src[ffn_d + i];
            }
        }
        free(gu);
    } else {
        uhg_linear(&ex->gate, x_in, NULL, gate_buf, T, use_omp);
        uhg_linear(&ex->up,   x_in, NULL, up_buf,   T, use_omp);
        for (size_t i = 0; i < (size_t)T * ffn_d; i++) {
            gate_buf[i] = act_fn(gate_buf[i], g_uhg.act_kind) * up_buf[i];
        }
    }
    uhg_linear(&ex->down, gate_buf, NULL, y_out, T, use_omp);
    free(gate_buf);
}

/* ============================================================================================================
 * Binary Index Loader (`uhg_index.bin` + `uhg_1d_weights.bin`)
 * ============================================================================================================ */

static const float *ptr_1d_checked(uint64_t byte_off, size_t n_floats, int *io_err) {
    if (byte_off == (uint64_t)-1) return NULL;
    if (!g_uhg.w1d_mf.ptr || byte_off > g_uhg.w1d_mf.size || n_floats * sizeof(float) > g_uhg.w1d_mf.size - (size_t)byte_off) {
        if (io_err) *io_err = 1;
        return NULL;
    }
    return (const float *)((const uint8_t *)g_uhg.w1d_mf.ptr + byte_off);
}

static int read_str128(const uint8_t *buf, size_t *off, size_t total, char out[256]) {
    if (*off + 2 > total) return -1;
    uint16_t slen = 0;
    memcpy(&slen, buf + *off, 2);
    *off += 2;
    if (slen >= 256 || *off + slen > total) return -1;
    memcpy(out, buf + *off, slen);
    out[slen] = '\0';
    *off += slen;
    return 0;
}

static uhg_gpu_mat_t to_gpu_mat_desc(const uhg_mat_t *m) {
    uhg_gpu_mat_t d;
    memset(&d, 0, sizeof(d));
    if (!m || !m->present) return d;
    d.present     = 1;
    d.r_orig      = m->r_orig;
    d.k_orig      = m->k_orig;
    d.r_pad       = m->r_pad;
    d.k_pad       = m->k_pad;
    d.bits        = m->bits;
    d.pre_diag    = m->pre_diag;
    d.scales_fp16 = m->scales_fp16;
    d.tiles       = m->tiles;
    return d;
}

static uhg_gpu_expert_t to_gpu_exp_desc(const uhg_expert_t *e) {
    uhg_gpu_expert_t d;
    d.gate    = to_gpu_mat_desc(&e->gate);
    d.up      = to_gpu_mat_desc(&e->up);
    d.down    = to_gpu_mat_desc(&e->down);
    d.gate_up = to_gpu_mat_desc(&e->gate_up);
    return d;
}

static void try_init_full_gpu_mode(void) {
    uhg_gpu_model_t desc;
    memset(&desc, 0, sizeof(desc));
    desc.max_seq               = g_uhg.max_seq;
    desc.n_layers              = g_uhg.n_layers;
    desc.d_model               = g_uhg.d_model;
    desc.ffn_dim               = g_uhg.ffn_dim;
    desc.vocab_size            = g_uhg.vocab_size;
    desc.n_heads               = g_uhg.n_heads;
    desc.n_kv_heads            = g_uhg.n_kv_heads;
    desc.head_dim              = g_uhg.head_dim;
    desc.rot_dim               = g_uhg.rot_dim;
    desc.rope_style            = g_uhg.rope_style;
    desc.act_kind              = g_uhg.act_kind;
    desc.norm_add_one          = g_uhg.norm_add_one;
    desc.tie_word_embeddings   = g_uhg.tie_word_embeddings;
    desc.n_experts             = g_uhg.n_experts;
    desc.moe_top_k             = g_uhg.moe_top_k;
    desc.moe_ffn_dim           = g_uhg.moe_ffn_dim;
    desc.norm_topk_prob        = g_uhg.norm_topk_prob;
    desc.has_shared_expert     = g_uhg.has_shared_expert;
    desc.shared_ffn_dim        = g_uhg.shared_ffn_dim;
    desc.has_gemma2_4norms     = g_uhg.has_gemma2_4norms;
    desc.rms_eps               = g_uhg.rms_eps;
    desc.embed_scale           = g_uhg.embed_scale;
    desc.routed_scaling_factor = g_uhg.routed_scaling_factor;
    desc.attn_softcap          = g_uhg.attn_softcap;
    desc.final_softcap         = g_uhg.final_softcap;
    desc.attn_scale            = g_uhg.attn_scale;
    desc.inv_freq              = g_uhg.inv_freq;
    desc.final_norm            = g_uhg.final_norm;
    desc.lm_head_bias          = g_uhg.lm_head_bias;
    desc.embed_tokens          = to_gpu_mat_desc(&g_uhg.embed_tokens);
    desc.lm_head               = to_gpu_mat_desc(&g_uhg.lm_head);

    desc.layers = (uhg_gpu_layer_t *)calloc(g_uhg.n_layers, sizeof(uhg_gpu_layer_t));
    if (!desc.layers) return;
    for (uint32_t l = 0; l < g_uhg.n_layers; l++) {
        const uhg_layer_t *SL = &g_uhg.layers[l];
        uhg_gpu_layer_t *DL = &desc.layers[l];
        DL->in_norm         = SL->in_norm;
        DL->post_attn_norm  = SL->post_attn_norm;
        DL->pre_ffn_norm    = SL->pre_ffn_norm;
        DL->post_ffn_norm   = SL->post_ffn_norm;
        DL->q_bias          = SL->q_bias;
        DL->k_bias          = SL->k_bias;
        DL->v_bias          = SL->v_bias;
        DL->o_bias          = SL->o_bias;
        DL->q_norm          = SL->q_norm;
        DL->k_norm          = SL->k_norm;
        DL->q_norm_per_head = SL->q_norm_per_head;
        DL->q_proj          = to_gpu_mat_desc(&SL->q_proj);
        DL->k_proj          = to_gpu_mat_desc(&SL->k_proj);
        DL->v_proj          = to_gpu_mat_desc(&SL->v_proj);
        DL->qkv_proj        = to_gpu_mat_desc(&SL->qkv_proj);
        DL->o_proj          = to_gpu_mat_desc(&SL->o_proj);
        DL->gate_proj       = to_gpu_mat_desc(&SL->gate_proj);
        DL->up_proj         = to_gpu_mat_desc(&SL->up_proj);
        DL->gate_up_proj    = to_gpu_mat_desc(&SL->gate_up_proj);
        DL->down_proj       = to_gpu_mat_desc(&SL->down_proj);
        DL->router_w        = SL->router_w;
        DL->router_bias     = SL->router_bias;
        DL->shared_gate_w   = SL->shared_gate_w;
        if (g_uhg.n_experts > 0 && SL->experts) {
            DL->experts = (uhg_gpu_expert_t *)calloc(g_uhg.n_experts, sizeof(uhg_gpu_expert_t));
            if (DL->experts) {
                for (uint32_t e = 0; e < g_uhg.n_experts; e++) {
                    DL->experts[e] = to_gpu_exp_desc(&SL->experts[e]);
                }
            }
        }
        DL->shared_exp = to_gpu_exp_desc(&SL->shared_exp);
    }

    void *ctx = hg_cuda_dispatch_uhg_init(&desc);
    for (uint32_t l = 0; l < g_uhg.n_layers; l++) free(desc.layers[l].experts);
    free(desc.layers);

    if (ctx != NULL) {
        g_uhg.gpu_ctx = ctx;
        /* Release unused host CPU KV-cache allocations when running 100% GPU-resident */
        for (uint32_t l = 0; l < g_uhg.n_layers; l++) {
            free(g_uhg.layers[l].k_cache); g_uhg.layers[l].k_cache = NULL;
            free(g_uhg.layers[l].v_cache); g_uhg.layers[l].v_cache = NULL;
        }
    }
}

static void track_mat_bounds(const uhg_mat_t *m) {
    if (!m->present) return;
    if (m->k_pad > g_uhg.max_k_pad) g_uhg.max_k_pad = m->k_pad;
    if (m->r_pad > g_uhg.max_r_pad) g_uhg.max_r_pad = m->r_pad;
}

UHG_API void uhg_free(void) {
    if (g_uhg.gpu_ctx) {
        hg_cuda_dispatch_uhg_free(g_uhg.gpu_ctx);
        g_uhg.gpu_ctx = NULL;
    }
    if (g_uhg.layers) {
        for (uint32_t l = 0; l < g_uhg.n_layers; l++) {
            uhg_layer_t *L = &g_uhg.layers[l];
            uhg_mmap_close(&L->q_proj.mf);
            uhg_mmap_close(&L->k_proj.mf);
            uhg_mmap_close(&L->v_proj.mf);
            uhg_mmap_close(&L->qkv_proj.mf);
            uhg_mmap_close(&L->o_proj.mf);
            uhg_mmap_close(&L->gate_proj.mf);
            uhg_mmap_close(&L->up_proj.mf);
            uhg_mmap_close(&L->gate_up_proj.mf);
            uhg_mmap_close(&L->down_proj.mf);
            if (L->experts) {
                for (uint32_t e = 0; e < g_uhg.n_experts; e++) {
                    uhg_mmap_close(&L->experts[e].gate.mf);
                    uhg_mmap_close(&L->experts[e].up.mf);
                    uhg_mmap_close(&L->experts[e].down.mf);
                    uhg_mmap_close(&L->experts[e].gate_up.mf);
                }
                free(L->experts);
            }
            uhg_mmap_close(&L->shared_exp.gate.mf);
            uhg_mmap_close(&L->shared_exp.up.mf);
            uhg_mmap_close(&L->shared_exp.down.mf);
            uhg_mmap_close(&L->shared_exp.gate_up.mf);
            free(L->k_cache);
            free(L->v_cache);
        }
        free(g_uhg.layers);
    }
    uhg_mmap_close(&g_uhg.embed_tokens.mf);
    if (!g_uhg.tie_word_embeddings) uhg_mmap_close(&g_uhg.lm_head.mf);
    uhg_mmap_close(&g_uhg.w1d_mf);
    free(g_uhg.scr_xq);
    free(g_uhg.scr_xsc);
    free(g_uhg.scr_ypad);
    memset(&g_uhg, 0, sizeof(g_uhg));
}

UHG_API int uhg_init(const char *hg_dir, int max_seq) {
    uhg_free();
    g_uhg.isa_tier = detect_uhg_isa();
    g_uhg.max_k_pad = 128;
    g_uhg.max_r_pad = 16;

    char idx_path[1024], w1d_path[1024];
    snprintf(idx_path, sizeof(idx_path), "%s/uhg_index.bin", hg_dir);
    snprintf(w1d_path, sizeof(w1d_path), "%s/uhg_1d_weights.bin", hg_dir);

    uhg_mmap_t idx_mf;
    if (uhg_mmap_open(idx_path, &idx_mf) != 0) return -1;
    if (uhg_mmap_open(w1d_path, &g_uhg.w1d_mf) != 0) { uhg_mmap_close(&idx_mf); return -2; }

    const uint8_t *b = (const uint8_t *)idx_mf.ptr;
    size_t sz = idx_mf.size;
    if (sz < 124 || memcmp(b, "UHG1", 4) != 0) {
        uhg_mmap_close(&idx_mf);
        uhg_free();
        return -3;
    }

    uint32_t u_hdr[24];
    float f_hdr[6];
    memcpy(u_hdr, b + 4, 24 * sizeof(uint32_t));
    memcpy(f_hdr, b + 100, 6 * sizeof(float));
    size_t off = 124;

    g_uhg.n_layers            = u_hdr[0];
    g_uhg.d_model             = u_hdr[1];
    g_uhg.ffn_dim             = u_hdr[2];
    g_uhg.vocab_size          = u_hdr[3];
    g_uhg.n_heads             = u_hdr[4];
    g_uhg.n_kv_heads          = u_hdr[5];
    g_uhg.head_dim            = u_hdr[6];
    g_uhg.rot_dim             = u_hdr[7];
    g_uhg.rope_style          = u_hdr[8];
    g_uhg.act_kind            = u_hdr[9];
    g_uhg.norm_add_one        = u_hdr[10];
    g_uhg.tie_word_embeddings = u_hdr[11];
    g_uhg.n_experts           = u_hdr[12];
    g_uhg.moe_top_k           = u_hdr[13];
    g_uhg.moe_ffn_dim         = u_hdr[14];
    g_uhg.norm_topk_prob      = u_hdr[15];
    g_uhg.has_shared_expert   = u_hdr[16];
    g_uhg.shared_ffn_dim      = u_hdr[17];
    g_uhg.has_gemma2_4norms   = u_hdr[18];
    int idx_max_seq           = (int)u_hdr[19];

    g_uhg.rms_eps               = f_hdr[0];
    g_uhg.embed_scale           = f_hdr[1];
    g_uhg.routed_scaling_factor = f_hdr[2];
    g_uhg.attn_softcap          = f_hdr[3];
    g_uhg.final_softcap         = f_hdr[4];
    g_uhg.attn_scale            = f_hdr[5];

    g_uhg.max_seq = (max_seq > 0) ? max_seq : (idx_max_seq > 0 ? idx_max_seq : 16384);
    if (g_uhg.max_seq > 65536) g_uhg.max_seq = 65536;

    if (g_uhg.n_layers == 0 || g_uhg.d_model == 0 || g_uhg.vocab_size == 0 ||
        g_uhg.n_heads == 0 || g_uhg.n_kv_heads == 0 || g_uhg.head_dim == 0 ||
        (g_uhg.n_heads % g_uhg.n_kv_heads) != 0 || g_uhg.rot_dim > g_uhg.head_dim) {
        uhg_mmap_close(&idx_mf); uhg_free(); return -3;
    }

    uint64_t g_offs[3];
    if (off + 3 * sizeof(uint64_t) > sz) { uhg_mmap_close(&idx_mf); uhg_free(); return -3; }
    memcpy(g_offs, b + off, 3 * sizeof(uint64_t));
    off += 3 * sizeof(uint64_t);
    int w1d_err = 0;
    g_uhg.inv_freq     = ptr_1d_checked(g_offs[0], g_uhg.rot_dim / 2u, &w1d_err);
    g_uhg.final_norm   = ptr_1d_checked(g_offs[1], g_uhg.d_model, &w1d_err);
    g_uhg.lm_head_bias = ptr_1d_checked(g_offs[2], g_uhg.vocab_size, &w1d_err);
    if (w1d_err || !g_uhg.inv_freq || !g_uhg.final_norm) {
        uhg_mmap_close(&idx_mf); uhg_free(); return -3;
    }

    char rel[256];
    if (read_str128(b, &off, sz, rel) != 0 || open_hg_blob_file(hg_dir, rel, &g_uhg.embed_tokens) != 0 || !g_uhg.embed_tokens.present) {
        uhg_mmap_close(&idx_mf); uhg_free(); return -4;
    }
    track_mat_bounds(&g_uhg.embed_tokens);

    if (read_str128(b, &off, sz, rel) != 0) { uhg_mmap_close(&idx_mf); uhg_free(); return -5; }
    if (g_uhg.tie_word_embeddings || rel[0] == '\0') {
        g_uhg.lm_head = g_uhg.embed_tokens;
        g_uhg.tie_word_embeddings = 1;
    } else {
        if (open_hg_blob_file(hg_dir, rel, &g_uhg.lm_head) != 0 || !g_uhg.lm_head.present) { uhg_mmap_close(&idx_mf); uhg_free(); return -6; }
    }
    track_mat_bounds(&g_uhg.lm_head);

    g_uhg.layers = (uhg_layer_t *)calloc(g_uhg.n_layers, sizeof(uhg_layer_t));
    size_t kv_elems = (size_t)g_uhg.max_seq * g_uhg.n_kv_heads * g_uhg.head_dim;
    size_t q_dim = (size_t)g_uhg.n_heads * g_uhg.head_dim;
    size_t kv_dim = (size_t)g_uhg.n_kv_heads * g_uhg.head_dim;

    for (uint32_t l = 0; l < g_uhg.n_layers; l++) {
        uhg_layer_t *L = &g_uhg.layers[l];
        uint64_t loffs[13];
        uint32_t qn_ph = 1;
        if (off + 13 * sizeof(uint64_t) + sizeof(uint32_t) > sz) { uhg_mmap_close(&idx_mf); uhg_free(); return -7; }
        memcpy(loffs, b + off, 13 * sizeof(uint64_t)); off += 13 * sizeof(uint64_t);
        memcpy(&qn_ph, b + off, sizeof(uint32_t));    off += sizeof(uint32_t);

        L->q_norm_per_head = (int)qn_ph;
        size_t qn_len = qn_ph ? g_uhg.head_dim : q_dim;
        size_t kn_len = qn_ph ? g_uhg.head_dim : kv_dim;
        L->in_norm        = ptr_1d_checked(loffs[0], g_uhg.d_model, &w1d_err);
        L->post_attn_norm = ptr_1d_checked(loffs[1], g_uhg.d_model, &w1d_err);
        L->pre_ffn_norm   = ptr_1d_checked(loffs[2], g_uhg.d_model, &w1d_err);
        L->post_ffn_norm  = ptr_1d_checked(loffs[3], g_uhg.d_model, &w1d_err);
        L->q_bias         = ptr_1d_checked(loffs[4], q_dim, &w1d_err);
        L->k_bias         = ptr_1d_checked(loffs[5], kv_dim, &w1d_err);
        L->v_bias         = ptr_1d_checked(loffs[6], kv_dim, &w1d_err);
        L->o_bias         = ptr_1d_checked(loffs[7], g_uhg.d_model, &w1d_err);
        L->q_norm         = ptr_1d_checked(loffs[8], qn_len, &w1d_err);
        L->k_norm         = ptr_1d_checked(loffs[9], kn_len, &w1d_err);
        L->router_w       = ptr_1d_checked(loffs[10], (size_t)g_uhg.n_experts * g_uhg.d_model, &w1d_err);
        L->router_bias    = ptr_1d_checked(loffs[11], g_uhg.n_experts, &w1d_err);
        L->shared_gate_w  = ptr_1d_checked(loffs[12], g_uhg.d_model, &w1d_err);
        if (w1d_err || !L->in_norm) { uhg_mmap_close(&idx_mf); uhg_free(); return -7; }

        uhg_mat_t *mats[9] = {
            &L->q_proj, &L->k_proj, &L->v_proj, &L->qkv_proj, &L->o_proj,
            &L->gate_proj, &L->up_proj, &L->gate_up_proj, &L->down_proj
        };
        for (int mi = 0; mi < 9; mi++) {
            if (read_str128(b, &off, sz, rel) != 0 || open_hg_blob_file(hg_dir, rel, mats[mi]) < 0) {
                uhg_mmap_close(&idx_mf); uhg_free(); return -8;
            }
            track_mat_bounds(mats[mi]);
        }
        int has_qkv = L->qkv_proj.present || (L->q_proj.present && L->k_proj.present && L->v_proj.present);
        if (!has_qkv || !L->o_proj.present) { uhg_mmap_close(&idx_mf); uhg_free(); return -8; }

        if (g_uhg.n_experts == 0) {
            int has_mlp = (L->gate_up_proj.present || (L->gate_proj.present && L->up_proj.present)) && L->down_proj.present;
            if (!has_mlp) { uhg_mmap_close(&idx_mf); uhg_free(); return -8; }
        } else {
            if (!L->router_w) { uhg_mmap_close(&idx_mf); uhg_free(); return -9; }
            L->experts = (uhg_expert_t *)calloc(g_uhg.n_experts, sizeof(uhg_expert_t));
            for (uint32_t e = 0; e < g_uhg.n_experts; e++) {
                uhg_mat_t *em[4] = {&L->experts[e].gate, &L->experts[e].up, &L->experts[e].down, &L->experts[e].gate_up};
                for (int k = 0; k < 4; k++) {
                    if (read_str128(b, &off, sz, rel) != 0 || open_hg_blob_file(hg_dir, rel, em[k]) < 0) {
                        uhg_mmap_close(&idx_mf); uhg_free(); return -9;
                    }
                    track_mat_bounds(em[k]);
                }
                int ok_ex = (L->experts[e].gate_up.present || (L->experts[e].gate.present && L->experts[e].up.present)) && L->experts[e].down.present;
                if (!ok_ex) { uhg_mmap_close(&idx_mf); uhg_free(); return -9; }
            }
            if (g_uhg.has_shared_expert) {
                uhg_mat_t *sm[4] = {&L->shared_exp.gate, &L->shared_exp.up, &L->shared_exp.down, &L->shared_exp.gate_up};
                for (int k = 0; k < 4; k++) {
                    if (read_str128(b, &off, sz, rel) != 0 || open_hg_blob_file(hg_dir, rel, sm[k]) < 0) {
                        uhg_mmap_close(&idx_mf); uhg_free(); return -10;
                    }
                    track_mat_bounds(sm[k]);
                }
            }
        }

        L->k_cache = (uint16_t *)malloc(kv_elems * sizeof(uint16_t));
        L->v_cache = (uint16_t *)malloc(kv_elems * sizeof(uint16_t));
        if (!L->k_cache || !L->v_cache) { uhg_mmap_close(&idx_mf); uhg_free(); return -11; }
    }

    uhg_mmap_close(&idx_mf);
    try_init_full_gpu_mode();
    g_uhg.cache_len = 0;
    g_uhg.ready = 1;
    return 0;
}

UHG_API void uhg_cache_reset(void) {
    g_uhg.cache_len = 0;
}

UHG_API int uhg_cache_len(void) {
    return g_uhg.cache_len;
}

UHG_API int uhg_cache_truncate(int new_len) {
    if (new_len < 0) new_len = 0;
    if (new_len < g_uhg.cache_len) g_uhg.cache_len = new_len;
    return g_uhg.cache_len;
}

UHG_API int uhg_cache_feed(const int32_t *ids, int n_ids, float *out_logits);

UHG_API int uhg_cache_feed_argmax(const int32_t *ids, int n_ids, int *out_best_tok) {
    if (!g_uhg.ready || n_ids <= 0 || !ids || !out_best_tok) return -1;
    if (g_uhg.cache_len + n_ids > g_uhg.max_seq) {
        g_uhg.cache_len = 0;
        if (n_ids > g_uhg.max_seq) {
            ids += (n_ids - g_uhg.max_seq);
            n_ids = g_uhg.max_seq;
        }
    }
    if (g_uhg.gpu_ctx != NULL) {
        int best = 0;
        if (!hg_cuda_dispatch_uhg_forward(g_uhg.gpu_ctx, ids, n_ids, g_uhg.cache_len, NULL, &best)) {
            return -2;
        }
        *out_best_tok = best;
        g_uhg.cache_len += n_ids;
        return g_uhg.cache_len;
    }
    float *lg = (float *)malloc((size_t)g_uhg.vocab_size * sizeof(float));
    if (!lg) return -1;
    int rc = uhg_cache_feed(ids, n_ids, lg);
    if (rc >= 0) {
        int bi = 0; float bv = lg[0];
        for (uint32_t v = 1; v < g_uhg.vocab_size; v++) {
            if (lg[v] > bv) { bv = lg[v]; bi = (int)v; }
        }
        *out_best_tok = bi;
    }
    free(lg);
    return rc;
}

UHG_API int uhg_cache_feed(const int32_t *ids, int n_ids, float *out_logits) {
    if (!g_uhg.ready || n_ids <= 0 || !ids || !out_logits) return -1;
    if (g_uhg.cache_len + n_ids > g_uhg.max_seq) {
        g_uhg.cache_len = 0;
        if (n_ids > g_uhg.max_seq) {
            ids += (n_ids - g_uhg.max_seq);
            n_ids = g_uhg.max_seq;
        }
    }
    if (g_uhg.gpu_ctx != NULL) {
        if (!hg_cuda_dispatch_uhg_forward(g_uhg.gpu_ctx, ids, n_ids, g_uhg.cache_len, out_logits, NULL)) {
            return -2;
        }
        g_uhg.cache_len += n_ids;
        return g_uhg.cache_len;
    }

    const int T = n_ids;
    const int base_pos = g_uhg.cache_len;
    const int D = (int)g_uhg.d_model;
    const int Hq = (int)g_uhg.n_heads;
    const int Hkv = (int)g_uhg.n_kv_heads;
    const int hd = (int)g_uhg.head_dim;
    const int q_dim = Hq * hd;
    const int kv_dim = Hkv * hd;
    const int kv_mul = Hq / Hkv;

    float *x      = (float *)malloc((size_t)T * D * sizeof(float));
    float *xn     = (float *)malloc((size_t)T * D * sizeof(float));
    float *q_buf  = (float *)malloc((size_t)T * q_dim * sizeof(float));
    float *k_buf  = (float *)malloc((size_t)T * kv_dim * sizeof(float));
    float *v_buf  = (float *)malloc((size_t)T * kv_dim * sizeof(float));
    float *att_o  = (float *)malloc((size_t)T * q_dim * sizeof(float));
    float *proj_o = (float *)malloc((size_t)T * D * sizeof(float));

    uhg_embed_lookup(ids, T, x);

    for (uint32_t l = 0; l < g_uhg.n_layers; l++) {
        uhg_layer_t *L = &g_uhg.layers[l];
        rmsnorm_rows(x, L->in_norm, xn, T, D, g_uhg.rms_eps, (int)g_uhg.norm_add_one);

        if (L->qkv_proj.present) {
            int qkv_d = q_dim + 2 * kv_dim;
            float *qkv = (float *)malloc((size_t)T * qkv_d * sizeof(float));
            uhg_linear(&L->qkv_proj, xn, NULL, qkv, T, 1);
            for (int t = 0; t < T; t++) {
                const float *st = qkv + (size_t)t * qkv_d;
                memcpy(q_buf + (size_t)t * q_dim,  st,                    q_dim * sizeof(float));
                memcpy(k_buf + (size_t)t * kv_dim, st + q_dim,            kv_dim * sizeof(float));
                memcpy(v_buf + (size_t)t * kv_dim, st + q_dim + kv_dim,   kv_dim * sizeof(float));
            }
            free(qkv);
        } else {
            uhg_linear(&L->q_proj, xn, L->q_bias, q_buf, T, 1);
            uhg_linear(&L->k_proj, xn, L->k_bias, k_buf, T, 1);
            uhg_linear(&L->v_proj, xn, L->v_bias, v_buf, T, 1);
        }

        apply_rope_and_qknorm(q_buf, T, base_pos, Hq,  hd, (int)g_uhg.rot_dim, L->q_norm, L->q_norm_per_head, g_uhg.rms_eps, (int)g_uhg.norm_add_one);
        apply_rope_and_qknorm(k_buf, T, base_pos, Hkv, hd, (int)g_uhg.rot_dim, L->k_norm, L->q_norm_per_head, g_uhg.rms_eps, (int)g_uhg.norm_add_one);

        /* Write new K, V into BF16 KV cache */
        for (int t = 0; t < T; t++) {
            uint16_t *kc = L->k_cache + (size_t)(base_pos + t) * kv_dim;
            uint16_t *vc = L->v_cache + (size_t)(base_pos + t) * kv_dim;
            const float *ks = k_buf + (size_t)t * kv_dim;
            const float *vs = v_buf + (size_t)t * kv_dim;
            for (int i = 0; i < kv_dim; i++) {
                kc[i] = f32_to_bf16(ks[i]);
                vc[i] = f32_to_bf16(vs[i]);
            }
        }

        /* Causal GQA Attention parallelized across (t, h) */
        const float sc = g_uhg.attn_scale;
        const float acap = g_uhg.attn_softcap;
        #pragma omp parallel for collapse(2) schedule(dynamic, 1)
        for (int t = 0; t < T; t++) {
            for (int h = 0; h < Hq; h++) {
                int seq_len = base_pos + t + 1;
                int kvh = h / kv_mul;
                const float *qh = q_buf + ((size_t)t * Hq + h) * hd;
                float *oh = att_o + ((size_t)t * Hq + h) * hd;
                float *scores = (float *)malloc((size_t)seq_len * sizeof(float));
                float max_s = -1e30f;

                for (int pos = 0; pos < seq_len; pos++) {
                    const uint16_t *kh = L->k_cache + (size_t)pos * kv_dim + kvh * hd;
                    float dot = 0.0f;
                    for (int i = 0; i < hd; i++) dot += qh[i] * bf16_to_f32(kh[i]);
                    float s = dot * sc;
                    if (acap > 0.0f) s = acap * tanhf(s / acap);
                    scores[pos] = s;
                    if (s > max_s) max_s = s;
                }
                float sum_e = 0.0f;
                for (int pos = 0; pos < seq_len; pos++) {
                    float e = expf(scores[pos] - max_s);
                    scores[pos] = e;
                    sum_e += e;
                }
                float inv_e = 1.0f / (sum_e + 1e-20f);
                for (int i = 0; i < hd; i++) oh[i] = 0.0f;
                for (int pos = 0; pos < seq_len; pos++) {
                    float w = scores[pos] * inv_e;
                    const uint16_t *vh = L->v_cache + (size_t)pos * kv_dim + kvh * hd;
                    for (int i = 0; i < hd; i++) oh[i] += w * bf16_to_f32(vh[i]);
                }
                free(scores);
            }
        }

        uhg_linear(&L->o_proj, att_o, L->o_bias, proj_o, T, 1);
        if (g_uhg.has_gemma2_4norms && L->post_attn_norm) {
            rmsnorm_rows(proj_o, L->post_attn_norm, proj_o, T, D, g_uhg.rms_eps, (int)g_uhg.norm_add_one);
        }
        for (size_t i = 0; i < (size_t)T * D; i++) x[i] += proj_o[i];

        /* Pre-FFN RMSNorm */
        const float *ffn_ln = (g_uhg.has_gemma2_4norms && L->pre_ffn_norm) ? L->pre_ffn_norm : L->post_attn_norm;
        if (ffn_ln) {
            rmsnorm_rows(x, ffn_ln, xn, T, D, g_uhg.rms_eps, (int)g_uhg.norm_add_one);
        } else {
            memcpy(xn, x, (size_t)T * D * sizeof(float));
        }

        /* Dense or MoE FFN */
        if (g_uhg.n_experts == 0) {
            uhg_expert_t dense_ex = {L->gate_proj, L->up_proj, L->down_proj, L->gate_up_proj};
            run_expert_mlp(&dense_ex, xn, proj_o, T, g_uhg.ffn_dim, 1);
        } else {
            memset(proj_o, 0, (size_t)T * D * sizeof(float));
            int E_cnt = (int)g_uhg.n_experts;
            int top_k = (int)g_uhg.moe_top_k;
            float *r_logits = (float *)malloc((size_t)E_cnt * sizeof(float));
            float *e_out = (float *)malloc((size_t)D * sizeof(float));

            for (int t = 0; t < T; t++) {
                const float *xt = xn + (size_t)t * D;
                float max_rl = -1e30f;
                for (int e = 0; e < E_cnt; e++) {
                    const float *rw = L->router_w + (size_t)e * D;
                    float dot = L->router_bias ? L->router_bias[e] : 0.0f;
                    for (int i = 0; i < D; i++) dot += xt[i] * rw[i];
                    r_logits[e] = dot;
                    if (dot > max_rl) max_rl = dot;
                }
                float sum_p = 0.0f;
                for (int e = 0; e < E_cnt; e++) {
                    r_logits[e] = expf(r_logits[e] - max_rl);
                    sum_p += r_logits[e];
                }
                for (int e = 0; e < E_cnt; e++) r_logits[e] /= (sum_p + 1e-20f);

                int sel_e[32];
                float sel_w[32];
                int k_lim = top_k <= 32 ? top_k : 32;
                float top_sum = 0.0f;
                for (int ki = 0; ki < k_lim; ki++) {
                    int best_i = 0;
                    float best_v = -1.0f;
                    for (int e = 0; e < E_cnt; e++) {
                        if (r_logits[e] > best_v) { best_v = r_logits[e]; best_i = e; }
                    }
                    sel_e[ki] = best_i;
                    sel_w[ki] = best_v;
                    top_sum += best_v;
                    r_logits[best_i] = -2.0f;
                }
                for (int ki = 0; ki < k_lim; ki++) {
                    float w = g_uhg.norm_topk_prob ? (sel_w[ki] / (top_sum + 1e-20f)) : sel_w[ki];
                    w *= g_uhg.routed_scaling_factor;
                    run_expert_mlp(&L->experts[sel_e[ki]], xt, e_out, 1, g_uhg.moe_ffn_dim, 0);
                    float *dst = proj_o + (size_t)t * D;
                    for (int i = 0; i < D; i++) dst[i] += w * e_out[i];
                }
            }
            free(r_logits);
            free(e_out);

            if (g_uhg.has_shared_expert) {
                float *sh_o = (float *)malloc((size_t)T * D * sizeof(float));
                run_expert_mlp(&L->shared_exp, xn, sh_o, T, g_uhg.shared_ffn_dim, 1);
                for (int t = 0; t < T; t++) {
                    float sg = 1.0f;
                    if (L->shared_gate_w) {
                        const float *xt = xn + (size_t)t * D;
                        float dot = 0.0f;
                        for (int i = 0; i < D; i++) dot += xt[i] * L->shared_gate_w[i];
                        sg = 1.0f / (1.0f + expf(-dot));
                    }
                    for (int i = 0; i < D; i++) proj_o[(size_t)t * D + i] += sg * sh_o[(size_t)t * D + i];
                }
                free(sh_o);
            }
        }

        if (g_uhg.has_gemma2_4norms && L->post_ffn_norm) {
            rmsnorm_rows(proj_o, L->post_ffn_norm, proj_o, T, D, g_uhg.rms_eps, (int)g_uhg.norm_add_one);
        }
        for (size_t i = 0; i < (size_t)T * D; i++) x[i] += proj_o[i];
    }

    /* Final RMSNorm + LM Head ONLY on the final token `T - 1` */
    float last_norm[16384];
    float *ln_last = (D <= 16384) ? last_norm : (float *)malloc((size_t)D * sizeof(float));
    rmsnorm_rows(x + (size_t)(T - 1) * D, g_uhg.final_norm, ln_last, 1, D, g_uhg.rms_eps, (int)g_uhg.norm_add_one);
    uhg_linear(&g_uhg.lm_head, ln_last, g_uhg.lm_head_bias, out_logits, 1, 1);
    if (g_uhg.final_softcap > 0.0f) {
        float fc = g_uhg.final_softcap;
        for (uint32_t v = 0; v < g_uhg.vocab_size; v++) {
            out_logits[v] = fc * tanhf(out_logits[v] / fc);
        }
    }
    if (ln_last != last_norm) free(ln_last);

    free(x); free(xn); free(q_buf); free(k_buf); free(v_buf); free(att_o); free(proj_o);
    g_uhg.cache_len += T;
    return g_uhg.cache_len;
}

static void apply_rope_and_qknorm_slotted(
    float *vec, int T, const int32_t *h_pos, int n_h, int hd, int rot_dim,
    const float *norm_w, int norm_per_head, float eps, int norm_add_one
) {
    int half = rot_dim / 2;
    for (int t = 0; t < T; t++) {
        float *vt = vec + (size_t)t * n_h * hd;
        if (norm_w) {
            if (norm_per_head) {
                for (int h = 0; h < n_h; h++) {
                    rmsnorm_rows(vt + h * hd, norm_w, vt + h * hd, 1, hd, eps, norm_add_one);
                }
            } else {
                rmsnorm_rows(vt, norm_w, vt, 1, n_h * hd, eps, norm_add_one);
            }
        }
        float pos = (float)h_pos[t];
        for (int h = 0; h < n_h; h++) {
            float *vh = vt + h * hd;
            if (g_uhg.rope_style == 0) {
                for (int i = 0; i < half; i++) {
                    float ang = pos * g_uhg.inv_freq[i];
                    float cs = cosf(ang), sn = sinf(ang);
                    float x0 = vh[i], x1 = vh[i + half];
                    vh[i]        = x0 * cs - x1 * sn;
                    vh[i + half] = x1 * cs + x0 * sn;
                }
            } else {
                for (int i = 0; i < half; i++) {
                    float ang = pos * g_uhg.inv_freq[i];
                    float cs = cosf(ang), sn = sinf(ang);
                    float x0 = vh[2 * i], x1 = vh[2 * i + 1];
                    vh[2 * i]     = x0 * cs - x1 * sn;
                    vh[2 * i + 1] = x1 * cs + x0 * sn;
                }
            }
        }
    }
}

/*
 * Slot-Isolated Multi-User Token Clubbing Step (`uhg_multi_slot_step`):
 *   Executes `T` stacked tokens across arbitrary independent user slots in ONE shared-weight pass
 *   (both 100%-GPU-resident CUDA/ROCm AND pure C11 CPU SIMD!), while guaranteeing strict per-slot
 *   KV isolation (`slot_a` never reads or writes `slot_b`) and routing `out_argmax[u]` / `out_logits[u]`
 *   strictly to user output `u` (`0 <= u < n_out`).
 */
UHG_API int uhg_multi_slot_step(
    const int32_t *h_ids,
    const int32_t *h_slots,
    const int32_t *h_pos,
    int T,
    int slot_stride,
    const int32_t *h_out_rows,
    int n_out,
    int32_t *h_out_argmax,
    float *h_out_logits
) {
    if (!g_uhg.ready || T <= 0 || slot_stride <= 0 || !h_ids || !h_slots || !h_pos) return -1;
    if (n_out < 0 || (n_out > 0 && !h_out_rows)) return -1;
    if (n_out > 0 && !h_out_argmax && !h_out_logits) return -1;

    for (int t = 0; t < T; t++) {
        if (h_slots[t] < 0 || h_pos[t] < 0 || h_pos[t] >= slot_stride) return -3;
        int64_t kv_row = (int64_t)h_slots[t] * (int64_t)slot_stride + (int64_t)h_pos[t];
        if (kv_row < 0 || kv_row >= (int64_t)g_uhg.max_seq) return -3;
    }
    for (int u = 0; u < n_out; u++) {
        if (h_out_rows[u] < 0 || h_out_rows[u] >= T) return -3;
    }

    /* Reset single-stream LCP cursor because multi-slot mode partitions the KV pool */
    g_uhg.cache_len = 0;

    if (g_uhg.gpu_ctx != NULL) {
        if (!hg_cuda_dispatch_uhg_step_slotted(
                g_uhg.gpu_ctx, h_ids, h_slots, h_pos, T, slot_stride,
                h_out_rows, n_out, h_out_argmax, h_out_logits)) {
            return -2;
        }
        return n_out;
    }

    const int D = (int)g_uhg.d_model;
    const int Hq = (int)g_uhg.n_heads;
    const int Hkv = (int)g_uhg.n_kv_heads;
    const int hd = (int)g_uhg.head_dim;
    const int q_dim = Hq * hd;
    const int kv_dim = Hkv * hd;
    const int kv_mul = Hq / Hkv;

    float *x      = (float *)malloc((size_t)T * D * sizeof(float));
    float *xn     = (float *)malloc((size_t)T * D * sizeof(float));
    float *q_buf  = (float *)malloc((size_t)T * q_dim * sizeof(float));
    float *k_buf  = (float *)malloc((size_t)T * kv_dim * sizeof(float));
    float *v_buf  = (float *)malloc((size_t)T * kv_dim * sizeof(float));
    float *att_o  = (float *)malloc((size_t)T * q_dim * sizeof(float));
    float *proj_o = (float *)malloc((size_t)T * D * sizeof(float));
    if (!x || !xn || !q_buf || !k_buf || !v_buf || !att_o || !proj_o) {
        free(x); free(xn); free(q_buf); free(k_buf); free(v_buf); free(att_o); free(proj_o);
        return -1;
    }

    uhg_embed_lookup(h_ids, T, x);

    for (uint32_t l = 0; l < g_uhg.n_layers; l++) {
        uhg_layer_t *L = &g_uhg.layers[l];
        rmsnorm_rows(x, L->in_norm, xn, T, D, g_uhg.rms_eps, (int)g_uhg.norm_add_one);

        if (L->qkv_proj.present) {
            int qkv_d = q_dim + 2 * kv_dim;
            float *qkv = (float *)malloc((size_t)T * qkv_d * sizeof(float));
            uhg_linear(&L->qkv_proj, xn, NULL, qkv, T, 1);
            for (int t = 0; t < T; t++) {
                const float *st = qkv + (size_t)t * qkv_d;
                memcpy(q_buf + (size_t)t * q_dim,  st,                    q_dim * sizeof(float));
                memcpy(k_buf + (size_t)t * kv_dim, st + q_dim,            kv_dim * sizeof(float));
                memcpy(v_buf + (size_t)t * kv_dim, st + q_dim + kv_dim,   kv_dim * sizeof(float));
            }
            free(qkv);
        } else {
            uhg_linear(&L->q_proj, xn, L->q_bias, q_buf, T, 1);
            uhg_linear(&L->k_proj, xn, L->k_bias, k_buf, T, 1);
            uhg_linear(&L->v_proj, xn, L->v_bias, v_buf, T, 1);
        }

        apply_rope_and_qknorm_slotted(q_buf, T, h_pos, Hq,  hd, (int)g_uhg.rot_dim, L->q_norm, L->q_norm_per_head, g_uhg.rms_eps, (int)g_uhg.norm_add_one);
        apply_rope_and_qknorm_slotted(k_buf, T, h_pos, Hkv, hd, (int)g_uhg.rot_dim, L->k_norm, L->q_norm_per_head, g_uhg.rms_eps, (int)g_uhg.norm_add_one);

        for (int t = 0; t < T; t++) {
            size_t kv_row = (size_t)h_slots[t] * (size_t)slot_stride + (size_t)h_pos[t];
            uint16_t *kc = L->k_cache + kv_row * (size_t)kv_dim;
            uint16_t *vc = L->v_cache + kv_row * (size_t)kv_dim;
            const float *ks = k_buf + (size_t)t * kv_dim;
            const float *vs = v_buf + (size_t)t * kv_dim;
            for (int i = 0; i < kv_dim; i++) {
                kc[i] = f32_to_bf16(ks[i]);
                vc[i] = f32_to_bf16(vs[i]);
            }
        }

        const float sc = g_uhg.attn_scale;
        const float acap = g_uhg.attn_softcap;
        #pragma omp parallel for collapse(2) schedule(dynamic, 1)
        for (int t = 0; t < T; t++) {
            for (int h = 0; h < Hq; h++) {
                int slot_i  = h_slots[t];
                int seq_len = h_pos[t] + 1;
                int kvh = h / kv_mul;
                const uint16_t *slot_k = L->k_cache + (size_t)slot_i * (size_t)slot_stride * (size_t)kv_dim;
                const uint16_t *slot_v = L->v_cache + (size_t)slot_i * (size_t)slot_stride * (size_t)kv_dim;
                const float *qh = q_buf + ((size_t)t * Hq + h) * hd;
                float *oh = att_o + ((size_t)t * Hq + h) * hd;
                float *scores = (float *)malloc((size_t)seq_len * sizeof(float));
                float max_s = -1e30f;

                for (int pos = 0; pos < seq_len; pos++) {
                    const uint16_t *kh = slot_k + (size_t)pos * kv_dim + kvh * hd;
                    float dot = 0.0f;
                    for (int i = 0; i < hd; i++) dot += qh[i] * bf16_to_f32(kh[i]);
                    float s = dot * sc;
                    if (acap > 0.0f) s = acap * tanhf(s / acap);
                    scores[pos] = s;
                    if (s > max_s) max_s = s;
                }
                float sum_e = 0.0f;
                for (int pos = 0; pos < seq_len; pos++) {
                    float e = expf(scores[pos] - max_s);
                    scores[pos] = e;
                    sum_e += e;
                }
                float inv_e = 1.0f / (sum_e + 1e-20f);
                for (int i = 0; i < hd; i++) oh[i] = 0.0f;
                for (int pos = 0; pos < seq_len; pos++) {
                    float w = scores[pos] * inv_e;
                    const uint16_t *vh = slot_v + (size_t)pos * kv_dim + kvh * hd;
                    for (int i = 0; i < hd; i++) oh[i] += w * bf16_to_f32(vh[i]);
                }
                free(scores);
            }
        }

        uhg_linear(&L->o_proj, att_o, L->o_bias, proj_o, T, 1);
        if (g_uhg.has_gemma2_4norms && L->post_attn_norm) {
            rmsnorm_rows(proj_o, L->post_attn_norm, proj_o, T, D, g_uhg.rms_eps, (int)g_uhg.norm_add_one);
        }
        for (size_t i = 0; i < (size_t)T * D; i++) x[i] += proj_o[i];

        const float *ffn_ln = (g_uhg.has_gemma2_4norms && L->pre_ffn_norm) ? L->pre_ffn_norm : L->post_attn_norm;
        if (ffn_ln) {
            rmsnorm_rows(x, ffn_ln, xn, T, D, g_uhg.rms_eps, (int)g_uhg.norm_add_one);
        } else {
            memcpy(xn, x, (size_t)T * D * sizeof(float));
        }

        if (g_uhg.n_experts == 0) {
            uhg_expert_t dense_ex = {L->gate_proj, L->up_proj, L->down_proj, L->gate_up_proj};
            run_expert_mlp(&dense_ex, xn, proj_o, T, g_uhg.ffn_dim, 1);
        } else {
            memset(proj_o, 0, (size_t)T * D * sizeof(float));
            int E_cnt = (int)g_uhg.n_experts;
            int top_k = (int)g_uhg.moe_top_k;
            float *r_logits = (float *)malloc((size_t)E_cnt * sizeof(float));
            float *e_out = (float *)malloc((size_t)D * sizeof(float));
            for (int t = 0; t < T; t++) {
                const float *xt = xn + (size_t)t * D;
                float max_rl = -1e30f;
                for (int e = 0; e < E_cnt; e++) {
                    const float *rw = L->router_w + (size_t)e * D;
                    float dot = L->router_bias ? L->router_bias[e] : 0.0f;
                    for (int i = 0; i < D; i++) dot += xt[i] * rw[i];
                    r_logits[e] = dot;
                    if (dot > max_rl) max_rl = dot;
                }
                float sum_p = 0.0f;
                for (int e = 0; e < E_cnt; e++) { r_logits[e] = expf(r_logits[e] - max_rl); sum_p += r_logits[e]; }
                for (int e = 0; e < E_cnt; e++) r_logits[e] /= (sum_p + 1e-20f);
                int sel_e[32]; float sel_w[32];
                int k_lim = top_k <= 32 ? top_k : 32;
                float top_sum = 0.0f;
                for (int ki = 0; ki < k_lim; ki++) {
                    int best_i = 0; float best_v = -1.0f;
                    for (int e = 0; e < E_cnt; e++) if (r_logits[e] > best_v) { best_v = r_logits[e]; best_i = e; }
                    sel_e[ki] = best_i; sel_w[ki] = best_v; top_sum += best_v; r_logits[best_i] = -2.0f;
                }
                for (int ki = 0; ki < k_lim; ki++) {
                    float w = (g_uhg.norm_topk_prob ? (sel_w[ki] / (top_sum + 1e-20f)) : sel_w[ki]) * g_uhg.routed_scaling_factor;
                    run_expert_mlp(&L->experts[sel_e[ki]], xt, e_out, 1, g_uhg.moe_ffn_dim, 0);
                    float *dst = proj_o + (size_t)t * D;
                    for (int i = 0; i < D; i++) dst[i] += w * e_out[i];
                }
            }
            free(r_logits); free(e_out);

            if (g_uhg.has_shared_expert) {
                float *sh_o = (float *)malloc((size_t)T * D * sizeof(float));
                run_expert_mlp(&L->shared_exp, xn, sh_o, T, g_uhg.shared_ffn_dim, 1);
                for (int t = 0; t < T; t++) {
                    float sg = 1.0f;
                    if (L->shared_gate_w) {
                        const float *xt = xn + (size_t)t * D;
                        float dot = 0.0f;
                        for (int i = 0; i < D; i++) dot += xt[i] * L->shared_gate_w[i];
                        sg = 1.0f / (1.0f + expf(-dot));
                    }
                    for (int i = 0; i < D; i++) proj_o[(size_t)t * D + i] += sg * sh_o[(size_t)t * D + i];
                }
                free(sh_o);
            }
        }

        if (g_uhg.has_gemma2_4norms && L->post_ffn_norm) {
            rmsnorm_rows(proj_o, L->post_ffn_norm, proj_o, T, D, g_uhg.rms_eps, (int)g_uhg.norm_add_one);
        }
        for (size_t i = 0; i < (size_t)T * D; i++) x[i] += proj_o[i];
    }

    if (n_out > 0) {
        size_t V = (size_t)g_uhg.vocab_size;
        float *ln_out = (float *)malloc((size_t)n_out * D * sizeof(float));
        float *lg_buf = h_out_logits ? h_out_logits : (float *)malloc((size_t)n_out * V * sizeof(float));
        if (!ln_out || !lg_buf) {
            free(ln_out);
            if (!h_out_logits) free(lg_buf);
            free(x); free(xn); free(q_buf); free(k_buf); free(v_buf); free(att_o); free(proj_o);
            return -1;
        }
        for (int u = 0; u < n_out; u++) {
            rmsnorm_rows(x + (size_t)h_out_rows[u] * D, g_uhg.final_norm, ln_out + (size_t)u * D, 1, D, g_uhg.rms_eps, (int)g_uhg.norm_add_one);
        }
        uhg_linear(&g_uhg.lm_head, ln_out, g_uhg.lm_head_bias, lg_buf, n_out, 1);
        if (g_uhg.final_softcap > 0.0f) {
            float fc = g_uhg.final_softcap;
            for (size_t idx = 0; idx < (size_t)n_out * V; idx++) {
                lg_buf[idx] = fc * tanhf(lg_buf[idx] / fc);
            }
        }
        if (h_out_argmax) {
            for (int u = 0; u < n_out; u++) {
                const float *row_lg = lg_buf + (size_t)u * V;
                int bi = 0; float bv = row_lg[0];
                for (size_t v = 1; v < V; v++) {
                    if (row_lg[v] > bv) { bv = row_lg[v]; bi = (int)v; }
                }
                h_out_argmax[u] = bi;
            }
        }
        free(ln_out);
        if (!h_out_logits) free(lg_buf);
    }

    free(x); free(xn); free(q_buf); free(k_buf); free(v_buf); free(att_o); free(proj_o);
    return n_out;
}

