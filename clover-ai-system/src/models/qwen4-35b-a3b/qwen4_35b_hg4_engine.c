/*
 * Native C11 / AVX2 / CUDA `HG4-16R-OP` Engine for `Qwen4-35B-A3B` (`libqwen4_35b_hg4_engine.so`)
 * (`clover-ai-system/src/models/qwen4-35b-a3b/qwen4_35b_hg4_engine.c`)
 *
 * Implements 100% of `Qwen/Qwen4-35B-A3B` in Clover's zero-dependency C11 + `libhg_cuda_accel.so` runtime:
 *   - 40 layers: 10 x (3 x GatedDeltaNet [`output_gate_type="sigmoid"`] + 1 x QwenSparseAttention [`QSA`, 1M ctx])
 *   - 4-stream Gated Hyper-Connections (`hc_count=4, hc_lowrank=256`, group-2048 `(1+w)` RMSNorm) + `final_hc_mixer`
 *   - Layer-1 `20.5B` Per-Layer N-gram Embedding (`PLE`, exact `int64` SplitMix64 prime-modulo hashing over 8 host
 *     `mmap` parts `ple_part_0..7.hg4` — `0 B` GPU VRAM, `< 1 us` AVX2 cache-line decode)
 *   - 256 routed `C35F` `4.125 bpw` `HG4-16R` SwiGLU experts (`top_k=8` + gated shared expert)
 *   - 32-Slot Multi-Request Clubbing (`qwen4_hg4_multi_slot_step`) & CUDA Graph Flash-Decoding!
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
#define Q4_X86 1
#define Q4_AVX2 __attribute__((target("avx2,fma,f16c")))
#else
#define Q4_X86 0
#define Q4_AVX2
#endif

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#define Q4_API __declspec(dllexport)
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#define Q4_API __attribute__((visibility("default")))
#endif

#include "../hg_cuda_hook.h"

enum {
    Q4_D            = 2048,
    Q4_HC           = 4,
    Q4_HC_D         = 8192,
    Q4_HC_LR        = 256,
    Q4_VOCAB        = 248320,
    Q4_MOE_INT      = 512,
    Q4_TOP_K        = 8,
    Q4_MAX_LAYERS   = 40,
    Q4_MAX_SLOTS    = 32,
    Q4_PLE_PARTS    = 8,
    Q4_PLE_SHARDS   = 128,
    Q4_PLE_SHARD_R  = 1250028,
    Q4_PLE_PART_R   = 20000448,
    Q4_PLE_STRIDE   = 66
};

static inline float q4_fp16_to_f32(uint16_t h) {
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

static inline uint16_t q4_f32_to_bf16(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

static inline float q4_bf16_to_f32(uint16_t b) {
    uint32_t u = ((uint32_t)b) << 16;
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
} q4_mmap_t;

static int q4_mmap_open(const char *path, q4_mmap_t *m) {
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

static void q4_mmap_close(q4_mmap_t *m) {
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
    uint32_t       R, K, bits;
    const float    *pre_diag;
    const uint16_t *scales_fp16;
    const uint8_t  *tiles;
} q4_mat_t;

static size_t parse_q4_mat(const uint8_t *blob, q4_mat_t *v) {
    uint32_t raw_k;
    memcpy(&v->R, blob + 0, 4);
    memcpy(&raw_k, blob + 4, 4);
    v->bits = (raw_k >> 28) == 8 ? 8u : 4u;
    v->K = raw_k & 0x0FFFFFFFu;
    size_t nb = v->K / 128;
    size_t off = 8;
    v->pre_diag = (const float *)(blob + off);
    off += (size_t)v->K * 4;
    v->scales_fp16 = (const uint16_t *)(blob + off);
    off += ((size_t)v->R * nb) * 2;
    v->tiles = blob + off;
    off += ((size_t)(v->R / 16) * nb) * (v->bits == 8u ? 2048u : 1024u);
    return off;
}

typedef struct {
    const float *hc_norm; /* [8192] */
    const float *inj_w;   /* [4 * 8192] or NULL */
    q4_mat_t     dn;      /* [256, 8192] */
    q4_mat_t     up;      /* [8192, 256] */
} q4_hc_t;

static void parse_q4_hc(const uint8_t *p, int use_combine, q4_hc_t *hc) {
    size_t off = 0;
    hc->hc_norm = (const float *)(p + off); off += Q4_HC_D * 4;
    if (use_combine) {
        hc->inj_w = (const float *)(p + off); off += (size_t)Q4_HC * Q4_HC_D * 4;
    } else {
        hc->inj_w = NULL;
    }
    uint32_t l_dn = 0, l_up = 0;
    memcpy(&l_dn, p + off, 4); off += 4;
    memcpy(&l_up, p + off, 4); off += 4;
    parse_q4_mat(p + off, &hc->dn); off += l_dn;
    parse_q4_mat(p + off, &hc->up);
}

typedef struct {
    uint32_t     k_cached;
    const float *gate_w;
    const float *sh_g;
    q4_mat_t     sh_w13;
    q4_mat_t     sh_dn;
} q4_moe_tail_t;

static void parse_q4_moe_tail(const uint8_t *p, q4_moe_tail_t *m) {
    uint32_t l_sh13 = 0, l_shdn = 0;
    memcpy(&m->k_cached, p + 0, 4);
    memcpy(&l_sh13,      p + 4, 4);
    memcpy(&l_shdn,      p + 8, 4);
    size_t off = 12;
    m->gate_w = (const float *)(p + off); off += (size_t)m->k_cached * Q4_D * 4;
    m->sh_g   = (const float *)(p + off); off += Q4_D * 4;
    parse_q4_mat(p + off, &m->sh_w13);    off += l_sh13;
    parse_q4_mat(p + off, &m->sh_dn);
}

typedef struct {
    q4_mmap_t     mf;
    uint32_t      k_exp;
    uint32_t      exp_stride;
    const float  *pre_diag_up;
    const uint8_t *exp_base;
} q4_experts_t;

static int open_q4_experts(const char *path, q4_experts_t *ex) {
    if (q4_mmap_open(path, &ex->mf) != 0) return -1;
    const uint8_t *p = (const uint8_t *)ex->mf.ptr;
    if (memcmp(p, "C35F", 4) != 0) return -2;
    memcpy(&ex->k_exp, p + 4, 4);
    memcpy(&ex->exp_stride, p + 24, 4);
    ex->pre_diag_up = (const float *)(p + 28);
    ex->exp_base    = p + 28 + Q4_D * 4;
    return 0;
}

typedef struct {
    int            present;
    q4_mmap_t      hdr_mf;
    q4_mmap_t      part_mfs[Q4_PLE_PARTS];
    int64_t        layer_mult[3];
    int64_t        head_offs[16];
    int64_t        head_vocs[16];
    const float   *norm_key;    /* [8192] */
    const float   *norm_query;  /* [8192] */
    const float   *norm_conv;   /* [8192] */
    const float   *conv_w;      /* [8192 * 4] */
    const float   *pre_diags;   /* [128 * 128] */
    q4_mat_t       key_proj;    /* [8192, 2048] */
    q4_mat_t       val_proj;    /* [2048, 2048] */
    int64_t        slot_hist[Q4_MAX_SLOTS][2];
    float         *cpu_conv_hist; /* [9 * 8192] */
} q4_ple_t;

typedef struct {
    uint32_t      kind; /* 0 = GDN, 1 = QSA */
    q4_mmap_t     mf;
    q4_hc_t       attn_hc, mlp_hc;
    /* GDN (kind == 0) */
    const float  *conv_w, *a_w, *b_w, *neg_exp_A, *dt_bias, *gdn_norm;
    q4_mat_t      qkv, z, out;
    float        *gdn_state, *conv_hist;
    /* QSA (kind == 1) */
    const float  *qn, *kn, *idx_qn, *idx_kn;
    q4_mat_t      q, k, v, o, idx_qk;
    uint16_t     *k_cache_bf16, *v_cache_bf16, *qsa_k_comp_bf16;
    float        *qsa_tail;
    /* MoE */
    q4_moe_tail_t moe;
    q4_experts_t  ex;
} q4_layer_t;

typedef struct {
    int           loaded;
    int           gpu_active;
    q4_mmap_t     layer_mf;
    const float  *pre_fce; /* [2048] */
    const float  *pre_fch; /* [8192] */
    q4_mat_t      fce, fch;
    q4_hc_t       attn_hc, mlp_hc, final_hc;
    const float  *qn, *kn, *idx_qn, *idx_kn;
    q4_mat_t      q, k, v, o, idx_qk;
    q4_moe_tail_t moe;
    q4_experts_t  ex;
    int64_t       last_t0_ple_hist[2];
    int           has_bonus_pending;
} q4_mtp_t;

static struct {
    int        ready;
    char       loaded_dir[1024];
    int        n_layers;
    int        max_seq;
    int        cache_len;
    int        snap_len;
    int64_t    snap_ple_hist[2];
    int        sess_snap_len;
    int64_t    sess_ple_hist[2];
    int        eos_token_id;
    uint32_t   qsa_budget, qsa_comp_ratio;
    uint8_t    lut16_u8[16];
    float      lut16_s8_f[16];
    float      inv_freq[32];
    q4_hc_t    final_hc;
    q4_mmap_t  meta_mf, emb_mf, lm_mf;
    q4_mat_t   emb_mat, lm_mat;
    q4_ple_t   ple;
    q4_layer_t layers[Q4_MAX_LAYERS];
    q4_mtp_t   mtp;
    float      cpu_last_hidden[Q4_D];
    void      *gpu_ctx;
} g_q4;

Q4_AVX2 static inline void q4_fwht128_inplace(float *buf) {
    const float inv_sqrt128 = 0.08838834764831845f;
#if Q4_X86
    const __m256 vnorm = _mm256_set1_ps(inv_sqrt128);
    for (int i = 0; i < 128; i += 8) {
        __m256 v = _mm256_loadu_ps(buf + i);
        __m256 a1 = _mm256_shuffle_ps(v, v, 0xA0), b1 = _mm256_shuffle_ps(v, v, 0xF5);
        v = _mm256_blend_ps(_mm256_add_ps(a1, b1), _mm256_sub_ps(a1, b1), 0xAA);
        __m256 a2 = _mm256_shuffle_ps(v, v, 0x44), b2 = _mm256_shuffle_ps(v, v, 0xEE);
        v = _mm256_blend_ps(_mm256_add_ps(a2, b2), _mm256_sub_ps(a2, b2), 0xCC);
        __m256 hi = _mm256_permute2f128_ps(v, v, 0x11), lo = _mm256_permute2f128_ps(v, v, 0x00);
        v = _mm256_blend_ps(_mm256_add_ps(lo, hi), _mm256_sub_ps(lo, hi), 0xF0);
        _mm256_storeu_ps(buf + i, v);
    }
    for (int h = 8; h < 128; h <<= 1) {
        for (int j = 0; j < 128; j += (h << 1)) {
            for (int k = 0; k < h; k += 8) {
                __m256 a = _mm256_loadu_ps(buf + j + k);
                __m256 b = _mm256_loadu_ps(buf + j + h + k);
                _mm256_storeu_ps(buf + j + k,     _mm256_add_ps(a, b));
                _mm256_storeu_ps(buf + j + h + k, _mm256_sub_ps(a, b));
            }
        }
    }
    for (int i = 0; i < 128; i += 8) {
        _mm256_storeu_ps(buf + i, _mm256_mul_ps(_mm256_loadu_ps(buf + i), vnorm));
    }
#else
    for (int h = 1; h < 128; h <<= 1) {
        for (int j = 0; j < 128; j += (h << 1)) {
            for (int k = 0; k < h; k++) {
                float a = buf[j + k], b = buf[j + h + k];
                buf[j + k] = a + b; buf[j + h + k] = a - b;
            }
        }
    }
    for (int i = 0; i < 128; i++) buf[i] *= inv_sqrt128;
#endif
}

/* Host-mmap PLE Lookup Callback (`0 B` GPU VRAM, `< 1 us` per token!) */
static void q4_ple_lookup_host_cb(
    void *user_ctx, const int *h_ids, const int *h_slots, const int *h_pos, int T, float *out_ple_emb
) {
    (void)user_ctx;
    q4_ple_t *P = &g_q4.ple;
    int64_t eos = (int64_t)g_q4.eos_token_id;

    /* Update per-slot 2-token history sequentially within each contiguous slot run, then decode 16 heads in parallel */
    int64_t s_sh0[512], s_sh1[512], s_sh2[512];
    int64_t *sh0 = (T <= 512) ? s_sh0 : (int64_t *)malloc((size_t)T * sizeof(int64_t));
    int64_t *sh1 = (T <= 512) ? s_sh1 : (int64_t *)malloc((size_t)T * sizeof(int64_t));
    int64_t *sh2 = (T <= 512) ? s_sh2 : (int64_t *)malloc((size_t)T * sizeof(int64_t));

    for (int t = 0; t < T; t++) {
        int slot = h_slots ? h_slots[t] : 0;
        if (slot < 0 || slot >= Q4_MAX_SLOTS) slot = 0;
        int pos_i = h_pos ? h_pos[t] : t;
        if (pos_i == 0) {
            P->slot_hist[slot][0] = eos; /* t - 2 */
            P->slot_hist[slot][1] = eos; /* t - 1 */
        }
        int64_t prev2 = P->slot_hist[slot][0];
        int64_t prev1 = P->slot_hist[slot][1];
        int64_t cur   = (int64_t)h_ids[t];

        if (cur < 0) {
            /* Continuous Thalamic/Vision soft token: reset n-gram history to EOS and mark -1 */
            sh0[t] = -1;
            sh1[t] = eos;
            sh2[t] = eos;
            P->slot_hist[slot][0] = eos;
            P->slot_hist[slot][1] = eos;
            continue;
        }

        /* `_shift_right_ignore_eos`: an EOS token starts a fresh segment for subsequent tokens */
        sh0[t] = cur;
        sh1[t] = (prev1 == eos) ? eos : prev1;
        sh2[t] = (prev1 == eos || prev2 == eos) ? eos : prev2;

        if (cur == eos) {
            P->slot_hist[slot][0] = eos;
            P->slot_hist[slot][1] = eos;
        } else {
            P->slot_hist[slot][0] = (prev1 == eos) ? eos : prev1;
            P->slot_hist[slot][1] = cur;
        }
    }

    #pragma omp parallel for schedule(static) if (T >= 4)
    for (int t = 0; t < T; t++) {
        float *dst_t = out_ple_emb + (size_t)t * Q4_D;
        if (sh0[t] < 0) {
            memset(dst_t, 0, Q4_D * sizeof(float));
            continue;
        }
        int64_t m2 = (sh0[t] * P->layer_mult[0]) ^ (sh1[t] * P->layer_mult[1]);
        int64_t m3 = m2 ^ (sh2[t] * P->layer_mult[2]);

        for (int h = 0; h < 16; h++) {
            int64_t mixed = (h < 8) ? m2 : m3;
            int64_t vsz   = P->head_vocs[h];
            int64_t rem   = mixed % vsz;
            if (rem < 0) rem += vsz;
            int64_t g_idx = rem + P->head_offs[h];

            int shard_id = (int)(g_idx / Q4_PLE_SHARD_R);
            int part_id  = (int)(g_idx / Q4_PLE_PART_R);
            size_t prow  = (size_t)(g_idx % Q4_PLE_PART_R);
            const uint8_t *rp = (const uint8_t *)P->part_mfs[part_id].ptr + prow * Q4_PLE_STRIDE;

            uint16_t sc_h;
            memcpy(&sc_h, rp, 2);
            float sc = q4_fp16_to_f32(sc_h);
            const uint8_t *pk = rp + 2;
            float wr[128];
            for (int j = 0; j < 64; j++) {
                uint8_t b = pk[j];
                wr[2 * j + 0] = g_q4.lut16_s8_f[b & 0x0Fu] * sc;
                wr[2 * j + 1] = g_q4.lut16_s8_f[b >> 4]    * sc;
            }
            q4_fwht128_inplace(wr);
            const float *pd = P->pre_diags + (size_t)shard_id * 128;
            float *dh = dst_t + h * 128;
            for (int i = 0; i < 128; i++) dh[i] = wr[i] * pd[i];
        }
    }

    if (sh0 != s_sh0) { free(sh0); free(sh1); free(sh2); }
}

/* ============================================================================================================
 * Portable AVX2 / OpenMP CPU Reference Execution (`CLOVER_CUDA_GPUS=cpu` fallback & parity verifier)
 * ============================================================================================================ */

static void q4_embed_lookup_row_cpu(int tok_id, float *out_2048) {
    if (tok_id < 0 || tok_id >= Q4_VOCAB) { memset(out_2048, 0, Q4_D * sizeof(float)); return; }
    const q4_mat_t *M = &g_q4.emb_mat;
    int rg = tok_id >> 4, r = tok_id & 15;
    int nb = Q4_D >> 7;
    for (int b = 0; b < nb; b++) {
        float sc = q4_fp16_to_f32(M->scales_fp16[((size_t)rg * nb + b) * 16 + r]);
        const uint8_t *tl = M->tiles + ((size_t)rg * nb + b) * 1024;
        float wr[128];
        for (int s = 0; s < 16; s++) {
            const uint8_t *sd = tl + s * 64 + r * 4;
            int c0 = s * 8;
            for (int j = 0; j < 4; j++) {
                uint8_t pk = sd[j];
                wr[c0 + j]     = g_q4.lut16_s8_f[pk & 0x0Fu] * sc;
                wr[c0 + 4 + j] = g_q4.lut16_s8_f[pk >> 4]    * sc;
            }
        }
        q4_fwht128_inplace(wr);
        const float *pd = M->pre_diag + b * 128;
        float *dst = out_2048 + b * 128;
        for (int i = 0; i < 128; i++) dst[i] = wr[i] * pd[i];
    }
}

static void q4_cpu_matmul(const q4_mat_t *M, const float *X, float *Y, int T, int swiglu_act) {
    if (hg_cuda_dispatch_matmul_f32(
            M->tiles, M->scales_fp16, M->pre_diag, M->R, M->K, M->bits, X, Y, T, swiglu_act ? 1 : 0, NULL)) {
        return;
    }
    const int nb = (int)(M->K / 128);
    const int n_rg = (int)(M->R / 16);
    float *x_rot = (float *)malloc((size_t)T * M->K * sizeof(float));
    for (int t = 0; t < T; t++) {
        float *xr = x_rot + (size_t)t * M->K;
        const float *xs = X + (size_t)t * M->K;
        for (uint32_t k = 0; k < M->K; k++) xr[k] = xs[k] * M->pre_diag[k];
        for (int b = 0; b < nb; b++) q4_fwht128_inplace(xr + b * 128);
    }

    int out_cols = swiglu_act ? (int)(M->R / 2) : (int)M->R;
    #pragma omp parallel for schedule(static)
    for (int rg = 0; rg < n_rg; rg++) {
        float acc[4][16];
        for (int t0 = 0; t0 < T; t0 += 4) {
            int tc = (t0 + 4 <= T) ? 4 : (T - t0);
            memset(acc, 0, sizeof(acc));
            for (int b = 0; b < nb; b++) {
                const uint16_t *sc16 = M->scales_fp16 + ((size_t)rg * nb + b) * 16;
                float scf[16];
                for (int r = 0; r < 16; r++) scf[r] = q4_fp16_to_f32(sc16[r]);
                if (M->bits == 8u) {
                    const uint8_t *tl = M->tiles + ((size_t)rg * nb + b) * 2048;
                    for (int s = 0; s < 32; s++) {
                        int c0 = b * 128 + s * 4;
                        const uint8_t *sd = tl + s * 64;
                        for (int r = 0; r < 16; r++) {
                            float w0 = ((int)sd[r * 4 + 0] - 128) * scf[r];
                            float w1 = ((int)sd[r * 4 + 1] - 128) * scf[r];
                            float w2 = ((int)sd[r * 4 + 2] - 128) * scf[r];
                            float w3 = ((int)sd[r * 4 + 3] - 128) * scf[r];
                            for (int ti = 0; ti < tc; ti++) {
                                const float *xt = x_rot + (size_t)(t0 + ti) * M->K + c0;
                                acc[ti][r] += w0 * xt[0] + w1 * xt[1] + w2 * xt[2] + w3 * xt[3];
                            }
                        }
                    }
                } else {
                    const uint8_t *tl = M->tiles + ((size_t)rg * nb + b) * 1024;
                    for (int s = 0; s < 16; s++) {
                        int c0 = b * 128 + s * 8;
                        const uint8_t *sd = tl + s * 64;
                        for (int r = 0; r < 16; r++) {
                            const uint8_t *sr = sd + r * 4;
                            float sr_sc = scf[r];
                            for (int j = 0; j < 4; j++) {
                                uint8_t pk = sr[j];
                                float wl = g_q4.lut16_s8_f[pk & 0x0Fu] * sr_sc;
                                float wh = g_q4.lut16_s8_f[pk >> 4]    * sr_sc;
                                for (int ti = 0; ti < tc; ti++) {
                                    const float *xt = x_rot + (size_t)(t0 + ti) * M->K + c0;
                                    acc[ti][r] += wl * xt[j] + wh * xt[4 + j];
                                }
                            }
                        }
                    }
                }
            }
            for (int ti = 0; ti < tc; ti++) {
                float *yt = Y + (size_t)(t0 + ti) * out_cols;
                if (swiglu_act) {
                    for (int r = 0; r < 8; r++) {
                        float g = acc[ti][r], u = acc[ti][8 + r];
                        yt[rg * 8 + r] = (g / (1.0f + expf(-g))) * u;
                    }
                } else {
                    for (int r = 0; r < 16; r++) yt[rg * 16 + r] = acc[ti][r];
                }
            }
        }
    }
    free(x_rot);
}

static void q4_cpu_group_rmsnorm(const float *x, const float *w, float *y, int T, int groups, int gsz) {
    int row_d = groups * gsz;
    for (int t = 0; t < T; t++) {
        for (int g = 0; g < groups; g++) {
            const float *xg = x + (size_t)t * row_d + g * gsz;
            const float *wg = w + (size_t)g * gsz;
            float *yg       = y + (size_t)t * row_d + g * gsz;
            double ss = 0.0;
            for (int i = 0; i < gsz; i++) ss += (double)xg[i] * xg[i];
            float inv = 1.0f / sqrtf((float)(ss / gsz) + 1e-6f);
            for (int i = 0; i < gsz; i++) yg[i] = xg[i] * inv * wg[i];
        }
    }
}

static void q4_cpu_hc_forward(const float *x_hc, const q4_hc_t *hc, float *out_u, float *out_inj, int T) {
    float *hn  = (float *)malloc((size_t)T * Q4_HC_D * sizeof(float));
    float *low = (float *)malloc((size_t)T * Q4_HC_LR * sizeof(float));
    float *up  = (float *)malloc((size_t)T * Q4_HC_D * sizeof(float));
    q4_cpu_group_rmsnorm(x_hc, hc->hc_norm, hn, T, Q4_HC, Q4_D);
    q4_cpu_matmul(&hc->dn, hn, low, T, 0);
    for (int i = 0; i < T * Q4_HC_LR; i++) {
        float v = low[i] * 0.25f;
        low[i] = v / (1.0f + expf(-v));
    }
    q4_cpu_matmul(&hc->up, low, up, T, 0);
    for (int t = 0; t < T; t++) {
        for (int d = 0; d < Q4_D; d++) {
            float acc = 0.0f;
            for (int s = 0; s < Q4_HC; s++) {
                float u_v = up[(size_t)t * Q4_HC_D + s * Q4_D + d];
                float w   = 1.0f / (1.0f + expf(-u_v));
                acc += w * hn[(size_t)t * Q4_HC_D + s * Q4_D + d];
            }
            out_u[(size_t)t * Q4_D + d] = acc * 0.25f;
        }
        if (hc->inj_w && out_inj) {
            const float *hnt = hn + (size_t)t * Q4_HC_D;
            for (int s = 0; s < Q4_HC; s++) {
                const float *wr = hc->inj_w + (size_t)s * Q4_HC_D;
                double dot = 0.0;
                for (int i = 0; i < Q4_HC_D; i++) dot += (double)hnt[i] * wr[i];
                float sc = (float)(dot * 0.25);
                out_inj[t * Q4_HC + s] = 2.0f / (1.0f + expf(-sc));
            }
        }
    }
    free(hn); free(low); free(up);
}

static void q4_cpu_run_moe(const float *u, float *y_out, int T, const q4_moe_tail_t *mt, const q4_experts_t *ex) {
    memset(y_out, 0, (size_t)T * Q4_D * sizeof(float));
    int   *topk_ids = (int *)malloc((size_t)T * Q4_TOP_K * sizeof(int));
    float *topk_w   = (float *)malloc((size_t)T * Q4_TOP_K * sizeof(float));

    for (int t = 0; t < T; t++) {
        const float *ut = u + (size_t)t * Q4_D;
        float logits[256], mx = -1e30f;
        for (int e = 0; e < 256; e++) {
            const float *gw = mt->gate_w + (size_t)e * Q4_D;
            float dot = 0.0f;
            for (int d = 0; d < Q4_D; d++) dot += ut[d] * gw[d];
            logits[e] = dot;
            if (dot > mx) mx = dot;
        }
        float probs[256], sp = 0.0f;
        for (int e = 0; e < 256; e++) { probs[e] = expf(logits[e] - mx); sp += probs[e]; }
        for (int e = 0; e < 256; e++) probs[e] /= sp;

        float w_sum = 0.0f;
        for (int k = 0; k < Q4_TOP_K; k++) {
            int bi = 0;
            for (int e = 1; e < 256; e++) if (probs[e] > probs[bi]) bi = e;
            topk_ids[t * Q4_TOP_K + k] = bi;
            topk_w[t * Q4_TOP_K + k]   = probs[bi];
            w_sum += probs[bi];
            probs[bi] = -1.0f;
        }
        for (int k = 0; k < Q4_TOP_K; k++) topk_w[t * Q4_TOP_K + k] /= (w_sum + 1e-12f);
    }

    for (int t = 0; t < T; t++) {
        const float *ut = u + (size_t)t * Q4_D;
        float *yt = y_out + (size_t)t * Q4_D;
        for (int k = 0; k < Q4_TOP_K; k++) {
            int e = topk_ids[t * Q4_TOP_K + k];
            float rw = topk_w[t * Q4_TOP_K + k];
            const uint8_t *ep = ex->exp_base + (size_t)e * ex->exp_stride;
            q4_mat_t gu_m, dn_m;
            gu_m.R = 1024; gu_m.K = 2048; gu_m.bits = 4;
            gu_m.pre_diag = ex->pre_diag_up;
            gu_m.scales_fp16 = (const uint16_t *)ep;
            gu_m.tiles = ep + 32768;
            parse_q4_mat(ep + 1081344, &dn_m);
            float hid[Q4_MOE_INT], ey[Q4_D];
            q4_cpu_matmul(&gu_m, ut, hid, 1, 1);
            q4_cpu_matmul(&dn_m, hid, ey, 1, 0);
            for (int d = 0; d < Q4_D; d++) yt[d] += ey[d] * rw;
        }
    }

    float *sh_hid = (float *)malloc((size_t)T * Q4_MOE_INT * sizeof(float));
    float *sh_out = (float *)malloc((size_t)T * Q4_D * sizeof(float));
    q4_cpu_matmul(&mt->sh_w13, u, sh_hid, T, 1);
    q4_cpu_matmul(&mt->sh_dn, sh_hid, sh_out, T, 0);
    for (int t = 0; t < T; t++) {
        const float *ut = u + (size_t)t * Q4_D;
        float gdot = 0.0f;
        for (int d = 0; d < Q4_D; d++) gdot += ut[d] * mt->sh_g[d];
        float sc = 1.0f / (1.0f + expf(-gdot));
        float *yt = y_out + (size_t)t * Q4_D;
        const float *st = sh_out + (size_t)t * Q4_D;
        for (int d = 0; d < Q4_D; d++) yt[d] += st[d] * sc;
    }
    free(sh_hid); free(sh_out); free(topk_ids); free(topk_w);
}

static void q4_cpu_step_ple_masked(
    const int *ids, const unsigned char *is_soft, int pos_off, int T, float *x_hc
) {
    if (!g_q4.ple.present) return;
    q4_ple_t *P = &g_q4.ple;
    int *safe_ids = (int *)malloc((size_t)T * sizeof(int));
    int *slots = (int *)calloc((size_t)T, sizeof(int));
    int *pos   = (int *)malloc((size_t)T * sizeof(int));
    for (int t = 0; t < T; t++) {
        safe_ids[t] = (is_soft && is_soft[t]) ? -1 : (ids ? ids[t] : 0);
        pos[t] = pos_off + t;
    }
    float *emb = (float *)malloc((size_t)T * Q4_D * sizeof(float));
    q4_ple_lookup_host_cb(NULL, safe_ids, slots, pos, T, emb);

    float *kp  = (float *)malloc((size_t)T * Q4_HC_D * sizeof(float));
    float *vp  = (float *)malloc((size_t)T * Q4_D * sizeof(float));
    float *qn  = (float *)malloc((size_t)T * Q4_HC_D * sizeof(float));
    float *gv  = (float *)malloc((size_t)T * Q4_HC_D * sizeof(float));
    float *gvn = (float *)malloc((size_t)T * Q4_HC_D * sizeof(float));
    q4_cpu_matmul(&P->key_proj, emb, kp, T, 0);
    q4_cpu_matmul(&P->val_proj, emb, vp, T, 0);
    q4_cpu_group_rmsnorm(kp, P->norm_key, kp, T, Q4_HC, Q4_D);
    q4_cpu_group_rmsnorm(x_hc, P->norm_query, qn, T, Q4_HC, Q4_D);

    const float inv_sqrt_d = 1.0f / sqrtf((float)Q4_D);
    for (int t = 0; t < T; t++) {
        if (is_soft && is_soft[t]) {
            memset(gv + (size_t)t * Q4_HC_D, 0, Q4_HC_D * sizeof(float));
            continue;
        }
        for (int s = 0; s < Q4_HC; s++) {
            const float *ks = kp + ((size_t)t * Q4_HC + s) * Q4_D;
            const float *qs = qn + ((size_t)t * Q4_HC + s) * Q4_D;
            const float *vt = vp + (size_t)t * Q4_D;
            float *dst = gv + ((size_t)t * Q4_HC + s) * Q4_D;
            double dot = 0.0;
            for (int d = 0; d < Q4_D; d++) dot += (double)ks[d] * qs[d];
            float gr = (float)dot * inv_sqrt_d;
            float ga = fabsf(gr) < 1e-6f ? 1e-6f : fabsf(gr);
            float gs = gr > 0.0f ? 1.0f : (gr < 0.0f ? -1.0f : 0.0f);
            float sig = 1.0f / (1.0f + expf(-(sqrtf(ga) * gs)));
            for (int d = 0; d < Q4_D; d++) dst[d] = sig * vt[d];
        }
    }
    q4_cpu_group_rmsnorm(gv, P->norm_conv, gvn, T, Q4_HC, Q4_D);
    if (is_soft) {
        for (int t = 0; t < T; t++) {
            if (is_soft[t]) memset(gvn + (size_t)t * Q4_HC_D, 0, Q4_HC_D * sizeof(float));
        }
    }

    if (pos_off == 0) memset(P->cpu_conv_hist, 0, 9 * Q4_HC_D * sizeof(float));
    for (int t = 0; t < T; t++) {
        if (is_soft && is_soft[t]) {
            /* Opus 5.5 PLE invariant: soft latent tokens have no discrete PLE ID and clear lag history */
            continue;
        }
        for (int c = 0; c < Q4_HC_D; c++) {
            const float *cw = P->conv_w + (size_t)c * 4;
            float acc = 0.0f;
            for (int tap = 0; tap < 4; tap++) {
                int lag = (3 - tap) * 3;
                float v = 0.0f;
                if (pos_off + t >= lag) {
                    if (t >= lag) {
                        if (!(is_soft && is_soft[t - lag])) v = gvn[(size_t)(t - lag) * Q4_HC_D + c];
                    } else {
                        v = P->cpu_conv_hist[(size_t)(9 - (lag - t)) * Q4_HC_D + c];
                    }
                }
                acc += v * cw[tap];
            }
            float cy = acc / (1.0f + expf(-acc));
            x_hc[(size_t)t * Q4_HC_D + c] += gv[(size_t)t * Q4_HC_D + c] + cy;
        }
    }
    int any_trailing_soft = 0;
    if (is_soft) {
        for (int t = (T > 9 ? T - 9 : 0); t < T; t++) {
            if (is_soft[t]) any_trailing_soft = 1;
        }
    }
    if (any_trailing_soft && is_soft[T - 1]) {
        memset(P->cpu_conv_hist, 0, 9 * Q4_HC_D * sizeof(float));
    } else {
        int keep = (T >= 9) ? 0 : (9 - T);
        if (keep > 0) memmove(P->cpu_conv_hist, P->cpu_conv_hist + (size_t)T * Q4_HC_D, (size_t)keep * Q4_HC_D * sizeof(float));
        int copy_n = 9 - keep;
        memcpy(P->cpu_conv_hist + (size_t)keep * Q4_HC_D, gvn + (size_t)(T - copy_n) * Q4_HC_D, (size_t)copy_n * Q4_HC_D * sizeof(float));
    }

    free(safe_ids); free(slots); free(pos); free(emb); free(kp); free(vp); free(qn); free(gv); free(gvn);
}

static void q4_cpu_step_ple(const int *ids, int pos_off, int T, float *x_hc) {
    q4_cpu_step_ple_masked(ids, NULL, pos_off, T, x_hc);
}

static void q4_cpu_forward_layer(q4_layer_t *lyr, float *x_hc, int pos_off, int T) {
    float *u      = (float *)malloc((size_t)T * Q4_D * sizeof(float));
    float *inj    = (float *)malloc((size_t)T * Q4_HC * sizeof(float));
    float *op_out = (float *)malloc((size_t)T * Q4_D * sizeof(float));

    q4_cpu_hc_forward(x_hc, &lyr->attn_hc, u, inj, T);

    if (lyr->kind == 0) {
        float *raw_qkv = (float *)malloc((size_t)T * 8192 * sizeof(float));
        float *mixed   = (float *)malloc((size_t)T * 8192 * sizeof(float));
        float *z       = (float *)malloc((size_t)T * 4096 * sizeof(float));
        float *y_attn  = (float *)malloc((size_t)T * 4096 * sizeof(float));
        q4_cpu_matmul(&lyr->qkv, u, raw_qkv, T, 0);
        q4_cpu_matmul(&lyr->z,   u, z,       T, 0);

        if (pos_off == 0) {
            memset(lyr->conv_hist, 0, 3 * 8192 * sizeof(float));
            memset(lyr->gdn_state, 0, 32 * 128 * 128 * sizeof(float));
        }
        #pragma omp parallel for schedule(static)
        for (int c = 0; c < 8192; c++) {
            const float *cw = lyr->conv_w + (size_t)c * 4;
            for (int t = 0; t < T; t++) {
                float acc = 0.0f;
                for (int tap = 0; tap < 4; tap++) {
                    int rel = t - 3 + tap;
                    if (rel >= 0) acc += raw_qkv[(size_t)rel * 8192 + c] * cw[tap];
                    else if (pos_off + rel >= 0) acc += lyr->conv_hist[(size_t)(3 + rel) * 8192 + c] * cw[tap];
                }
                mixed[(size_t)t * 8192 + c] = acc / (1.0f + expf(-acc));
            }
        }
        int keep = (T >= 3) ? 0 : (3 - T);
        if (keep > 0) memmove(lyr->conv_hist, lyr->conv_hist + (size_t)T * 8192, (size_t)keep * 8192 * sizeof(float));
        memcpy(lyr->conv_hist + (size_t)keep * 8192, raw_qkv + (size_t)(T - (3 - keep)) * 8192, (size_t)(3 - keep) * 8192 * sizeof(float));

        float *g_val    = (float *)malloc((size_t)T * 32 * sizeof(float));
        float *beta_val = (float *)malloc((size_t)T * 32 * sizeof(float));
        for (int t = 0; t < T; t++) {
            const float *ut = u + (size_t)t * Q4_D;
            for (int h = 0; h < 32; h++) {
                const float *aw = lyr->a_w + (size_t)h * Q4_D;
                const float *bw = lyr->b_w + (size_t)h * Q4_D;
                float da = 0.0f, db = 0.0f;
                for (int d = 0; d < Q4_D; d++) { da += ut[d] * aw[d]; db += ut[d] * bw[d]; }
                float sp = da + lyr->dt_bias[h];
                sp = (sp > 20.0f) ? sp : log1pf(expf(sp));
                g_val[t * 32 + h]    = lyr->neg_exp_A[h] * sp;
                beta_val[t * 32 + h] = 1.0f / (1.0f + expf(-db));
            }
        }

        const float inv_sqrt128 = 1.0f / sqrtf(128.0f);
        #pragma omp parallel for schedule(static)
        for (int vh = 0; vh < 32; vh++) {
            int kh = vh / 2;
            float *st = lyr->gdn_state + (size_t)vh * 128 * 128;
            for (int t = 0; t < T; t++) {
                const float *q_raw = mixed + (size_t)t * 8192 + kh * 128;
                const float *k_raw = mixed + (size_t)t * 8192 + 2048 + kh * 128;
                const float *v_raw = mixed + (size_t)t * 8192 + 4096 + vh * 128;
                float qf[128], kf[128];
                double sq = 0.0, sk = 0.0;
                for (int d = 0; d < 128; d++) { sq += (double)q_raw[d] * q_raw[d]; sk += (double)k_raw[d] * k_raw[d]; }
                float iq = (1.0f / sqrtf((float)sq + 1e-6f)) * inv_sqrt128;
                float ik = 1.0f / sqrtf((float)sk + 1e-6f);
                for (int d = 0; d < 128; d++) { qf[d] = q_raw[d] * iq; kf[d] = k_raw[d] * ik; }

                float dec = expf(g_val[t * 32 + vh]);
                float b_t = beta_val[t * 32 + vh];
                float *yt = y_attn + (size_t)t * 4096 + vh * 128;
                for (int vd = 0; vd < 128; vd++) {
                    float *srow = st + vd * 128;
                    float rem = 0.0f;
                    for (int kd = 0; kd < 128; kd++) { srow[kd] *= dec; rem += srow[kd] * kf[kd]; }
                    float delta = (v_raw[vd] - rem) * b_t;
                    float yv = 0.0f;
                    for (int kd = 0; kd < 128; kd++) { srow[kd] += delta * kf[kd]; yv += srow[kd] * qf[kd]; }
                    yt[vd] = yv;
                }
                const float *zt = z + (size_t)t * 4096 + vh * 128;
                double ss = 0.0;
                for (int d = 0; d < 128; d++) ss += (double)yt[d] * yt[d];
                float inv = 1.0f / sqrtf((float)(ss / 128.0) + 1e-6f);
                for (int d = 0; d < 128; d++) {
                    /* `output_gate_type = "sigmoid"` in Qwen4! */
                    float sig_z = 1.0f / (1.0f + expf(-zt[d]));
                    yt[d] = (yt[d] * inv * lyr->gdn_norm[d]) * sig_z;
                }
            }
        }
        q4_cpu_matmul(&lyr->out, y_attn, op_out, T, 0);
        free(raw_qkv); free(mixed); free(z); free(y_attn); free(g_val); free(beta_val);
    } else {
        float *qg     = (float *)malloc((size_t)T * 8192 * sizeof(float));
        float *k      = (float *)malloc((size_t)T * 512 * sizeof(float));
        float *v      = (float *)malloc((size_t)T * 512 * sizeof(float));
        float *y_attn = (float *)malloc((size_t)T * 4096 * sizeof(float));
        q4_cpu_matmul(&lyr->q, u, qg, T, 0);
        q4_cpu_matmul(&lyr->k, u, k,  T, 0);
        q4_cpu_matmul(&lyr->v, u, v,  T, 0);

        for (int t = 0; t < T; t++) {
            int abs_pos = pos_off + t;
            float cs[32], sn[32];
            for (int d = 0; d < 32; d++) {
                float ang = (float)abs_pos * g_q4.inv_freq[d];
                cs[d] = cosf(ang); sn[d] = sinf(ang);
            }
            for (int h = 0; h < 16; h++) {
                float *qh = qg + (size_t)t * 8192 + h * 512;
                q4_cpu_group_rmsnorm(qh, lyr->qn, qh, 1, 1, 256);
                for (int d = 0; d < 32; d++) {
                    float f1 = qh[d], f2 = qh[32 + d];
                    qh[d] = f1 * cs[d] - f2 * sn[d];
                    qh[32 + d] = f2 * cs[d] + f1 * sn[d];
                }
            }
            for (int kh = 0; kh < 2; kh++) {
                float *kh_p = k + (size_t)t * 512 + kh * 256;
                q4_cpu_group_rmsnorm(kh_p, lyr->kn, kh_p, 1, 1, 256);
                for (int d = 0; d < 32; d++) {
                    float f1 = kh_p[d], f2 = kh_p[32 + d];
                    kh_p[d] = f1 * cs[d] - f2 * sn[d];
                    kh_p[32 + d] = f2 * cs[d] + f1 * sn[d];
                }
            }
            uint16_t *kd = lyr->k_cache_bf16 + (size_t)abs_pos * 512;
            uint16_t *vd = lyr->v_cache_bf16 + (size_t)abs_pos * 512;
            for (int d = 0; d < 512; d++) {
                kd[d] = q4_f32_to_bf16(k[(size_t)t * 512 + d]);
                vd[d] = q4_f32_to_bf16(v[(size_t)t * 512 + d]);
            }
        }

        const float scale = 1.0f / 16.0f;
        #pragma omp parallel for schedule(static)
        for (int h = 0; h < 16; h++) {
            int kv_h = h / 8;
            for (int t = 0; t < T; t++) {
                int abs_pos = pos_off + t;
                const float *qh = qg + (size_t)t * 8192 + h * 512;
                const float *gh = qh + 256;
                float m_max = -1e30f, l_sum = 0.0f, out_h[256] = {0};
                for (int j = 0; j <= abs_pos; j++) {
                    const uint16_t *kj = lyr->k_cache_bf16 + (size_t)j * 512 + kv_h * 256;
                    const uint16_t *vj = lyr->v_cache_bf16 + (size_t)j * 512 + kv_h * 256;
                    float dot = 0.0f;
                    for (int d = 0; d < 256; d++) dot += qh[d] * q4_bf16_to_f32(kj[d]);
                    dot *= scale;
                    if (dot > m_max) {
                        float alpha = expf(m_max - dot);
                        l_sum = l_sum * alpha + 1.0f;
                        for (int d = 0; d < 256; d++) out_h[d] = out_h[d] * alpha + q4_bf16_to_f32(vj[d]);
                        m_max = dot;
                    } else {
                        float w = expf(dot - m_max);
                        l_sum += w;
                        for (int d = 0; d < 256; d++) out_h[d] += w * q4_bf16_to_f32(vj[d]);
                    }
                }
                float inv_l = 1.0f / (l_sum + 1e-12f);
                float *yh = y_attn + (size_t)t * 4096 + h * 256;
                for (int d = 0; d < 256; d++) yh[d] = (out_h[d] * inv_l) * (1.0f / (1.0f + expf(-gh[d])));
            }
        }
        q4_cpu_matmul(&lyr->o, y_attn, op_out, T, 0);
        free(qg); free(k); free(v); free(y_attn);
    }

    for (int t = 0; t < T; t++)
        for (int s = 0; s < Q4_HC; s++) {
            float iw = inj[t * Q4_HC + s];
            float *xh = x_hc + ((size_t)t * Q4_HC + s) * Q4_D;
            const float *op = op_out + (size_t)t * Q4_D;
            for (int d = 0; d < Q4_D; d++) xh[d] += op[d] * iw;
        }

    q4_cpu_hc_forward(x_hc, &lyr->mlp_hc, u, inj, T);
    q4_cpu_run_moe(u, op_out, T, &lyr->moe, &lyr->ex);

    for (int t = 0; t < T; t++)
        for (int s = 0; s < Q4_HC; s++) {
            float iw = inj[t * Q4_HC + s];
            float *xh = x_hc + ((size_t)t * Q4_HC + s) * Q4_D;
            const float *op = op_out + (size_t)t * Q4_D;
            for (int d = 0; d < Q4_D; d++) xh[d] += op[d] * iw;
        }

    free(u); free(inj); free(op_out);
}

/* ============================================================================================================
 * Model Initialization, Full-GPU-Resident Setup & Exported C ABI (`qwen4_hg4_*`)
 * ============================================================================================================ */

static hg_mat_desc_t q4_to_hg_mat(const q4_mat_t *m) {
    hg_mat_desc_t d;
    d.R = m->R; d.K = m->K; d.bits = m->bits;
    d.pre_diag = m->pre_diag; d.scales_fp16 = m->scales_fp16; d.tiles = m->tiles;
    return d;
}

static void try_init_q4_gpu_mode(void) {
    hg_model_desc_t desc;
    memset(&desc, 0, sizeof(desc));
    desc.n_layers       = g_q4.n_layers;
    desc.max_seq        = g_q4.max_seq;
    desc.max_slots      = Q4_MAX_SLOTS;
    desc.d_model        = Q4_D;
    desc.vocab_size     = Q4_VOCAB;
    desc.rms_eps        = 1e-6f;
    desc.bf16_round     = 0;
    desc.lut16_u8       = g_q4.lut16_u8;
    desc.inv_freq       = g_q4.inv_freq;
    desc.inv_freq_len   = 32u;
    desc.emb_mat        = q4_to_hg_mat(&g_q4.emb_mat);
    desc.lm_mat         = q4_to_hg_mat(&g_q4.lm_mat);
    desc.hc_count       = Q4_HC;
    desc.hc_lowrank     = Q4_HC_LR;
    desc.final_hc_norm  = g_q4.final_hc.hc_norm;
    desc.final_hc_dn    = q4_to_hg_mat(&g_q4.final_hc.dn);
    desc.final_hc_up    = q4_to_hg_mat(&g_q4.final_hc.up);
    desc.ple_lookup_cb  = g_q4.ple.present ? q4_ple_lookup_host_cb : NULL;
    desc.ple_user_ctx   = NULL;
    desc.layers         = (hg_layer_desc_t *)calloc((size_t)g_q4.n_layers, sizeof(hg_layer_desc_t));
    if (!desc.layers) return;

    for (int l = 0; l < g_q4.n_layers; l++) {
        const q4_layer_t *SL = &g_q4.layers[l];
        hg_layer_desc_t  *DL = &desc.layers[l];
        DL->ffn_kind     = HG_FFN_MOE;
        DL->attn_hc_norm = SL->attn_hc.hc_norm;
        DL->attn_hc_inj  = SL->attn_hc.inj_w;
        DL->attn_hc_dn   = q4_to_hg_mat(&SL->attn_hc.dn);
        DL->attn_hc_up   = q4_to_hg_mat(&SL->attn_hc.up);
        DL->mlp_hc_norm  = SL->mlp_hc.hc_norm;
        DL->mlp_hc_inj   = SL->mlp_hc.inj_w;
        DL->mlp_hc_dn    = q4_to_hg_mat(&SL->mlp_hc.dn);
        DL->mlp_hc_up    = q4_to_hg_mat(&SL->mlp_hc.up);

        if (l == 1 && g_q4.ple.present) {
            DL->has_ple           = 1;
            DL->ple_conv_dilation = 3u;
            DL->ple_norm_key      = g_q4.ple.norm_key;
            DL->ple_norm_query    = g_q4.ple.norm_query;
            DL->ple_norm_conv     = g_q4.ple.norm_conv;
            DL->ple_conv_w        = g_q4.ple.conv_w;
            DL->ple_key_proj      = q4_to_hg_mat(&g_q4.ple.key_proj);
            DL->ple_val_proj      = q4_to_hg_mat(&g_q4.ple.val_proj);
        }

        if (SL->kind == 0) {
            DL->seq_kind         = HG_SEQ_GDN;
            DL->conv_channels    = SL->qkv.R;
            DL->conv_taps        = 4u;
            DL->n_v_heads        = 32u;
            DL->n_k_heads        = 16u;
            DL->qkv_dim          = SL->qkv.R;
            DL->z_dim            = SL->z.R;
            DL->conv_w           = SL->conv_w;
            DL->a_w              = SL->a_w;
            DL->b_w              = SL->b_w;
            DL->neg_exp_A        = SL->neg_exp_A;
            DL->dt_bias          = SL->dt_bias;
            DL->sub_norm         = SL->gdn_norm;
            DL->gdn_gate_sigmoid = 1;
            DL->qkv              = q4_to_hg_mat(&SL->qkv);
            DL->z                = q4_to_hg_mat(&SL->z);
            DL->seq_out          = q4_to_hg_mat(&SL->out);
        } else {
            DL->seq_kind           = HG_SEQ_GQA;
            DL->n_heads            = 16u;
            DL->n_kv_heads         = 2u;
            DL->head_dim           = 256u;
            DL->rot_dim            = 64u;
            DL->has_attn_gate      = 1;
            DL->attn_scale         = 1.0f / 16.0f;
            DL->qn                 = SL->qn;
            DL->kn                 = SL->kn;
            DL->q                  = q4_to_hg_mat(&SL->q);
            DL->k                  = q4_to_hg_mat(&SL->k);
            DL->v                  = q4_to_hg_mat(&SL->v);
            DL->o                  = q4_to_hg_mat(&SL->o);
            DL->has_qsa_indexer    = 1;
            DL->qsa_n_heads        = 4u;
            DL->qsa_head_dim       = 128u;
            DL->qsa_budget         = g_q4.qsa_budget;
            DL->qsa_compress_ratio = g_q4.qsa_comp_ratio;
            DL->qsa_qn             = SL->idx_qn;
            DL->qsa_kn             = SL->idx_kn;
            DL->qsa_qk_proj        = q4_to_hg_mat(&SL->idx_qk);
        }

        DL->n_experts_routed = SL->moe.k_cached;
        DL->n_experts_stored = SL->ex.k_exp;
        DL->top_k            = Q4_TOP_K;
        DL->moe_in_dim       = Q4_D;
        DL->moe_ffn_dim      = Q4_MOE_INT;
        DL->shared_ffn_dim   = Q4_MOE_INT;
        DL->exp_stride       = SL->ex.exp_stride;
        DL->up_tiles_off     = 32768u;
        DL->dn_blob_off      = 1081344u;
        DL->router_mode      = 0;
        DL->up_act_mode      = 1;
        DL->sh_act_mode      = 1;
        DL->bf16_round       = 0;
        DL->has_latent_proj  = 0;
        DL->routed_scale     = 1.0f;
        DL->gate_w           = SL->moe.gate_w;
        DL->sh_g             = SL->moe.sh_g;
        DL->pre_diag_up      = SL->ex.pre_diag_up;
        DL->exp_base         = SL->ex.exp_base;
        DL->sh_up            = q4_to_hg_mat(&SL->moe.sh_w13);
        DL->sh_dn            = q4_to_hg_mat(&SL->moe.sh_dn);
    }

    void *ctx = hg_cuda_dispatch_engine_init(&desc);
    free(desc.layers);
    if (ctx != NULL) {
        g_q4.gpu_ctx = ctx;
        for (int l = 0; l < g_q4.n_layers; l++) {
            free(g_q4.layers[l].gdn_state);    g_q4.layers[l].gdn_state = NULL;
            free(g_q4.layers[l].conv_hist);    g_q4.layers[l].conv_hist = NULL;
            free(g_q4.layers[l].k_cache_bf16); g_q4.layers[l].k_cache_bf16 = NULL;
            free(g_q4.layers[l].v_cache_bf16); g_q4.layers[l].v_cache_bf16 = NULL;
        }
    }
}

static int q4_mtp_env_enabled(void) {
    const char *env = getenv("CLOVER_QWEN4_MTP");
    if (!env || !env[0]) return 1;
    if (strcmp(env, "0") == 0 || strcmp(env, "off") == 0 || strcmp(env, "OFF") == 0 ||
        strcmp(env, "false") == 0 || strcmp(env, "FALSE") == 0 ||
        strcmp(env, "no") == 0 || strcmp(env, "none") == 0) {
        return 0;
    }
    return 1;
}

static void close_q4_mtp(void) {
    q4_mmap_close(&g_q4.mtp.layer_mf);
    q4_mmap_close(&g_q4.mtp.ex.mf);
    memset(&g_q4.mtp, 0, sizeof(g_q4.mtp));
}

static void try_init_q4_mtp(const char *hg4_dir) {
    memset(&g_q4.mtp, 0, sizeof(g_q4.mtp));
    if (!g_q4.gpu_ctx || !q4_mtp_env_enabled()) return;

    char path_l[1024], path_e[1024];
    snprintf(path_l, sizeof(path_l), "%s/mtp_layer_00.hg4", hg4_dir);
    snprintf(path_e, sizeof(path_e), "%s/mtp_experts_00.hg4", hg4_dir);
    if (q4_mmap_open(path_l, &g_q4.mtp.layer_mf) != 0) return;
    if (open_q4_experts(path_e, &g_q4.mtp.ex) != 0) {
        close_q4_mtp();
        return;
    }

    const uint8_t *mp = (const uint8_t *)g_q4.mtp.layer_mf.ptr;
    size_t msz = g_q4.mtp.layer_mf.size;
    if (msz < 8 + (Q4_D + Q4_HC_D) * 4 + 20 || memcmp(mp, "Q4MT", 4) != 0) {
        close_q4_mtp();
        return;
    }
    uint32_t ver = 0;
    memcpy(&ver, mp + 4, 4);
    if (ver != 1u) {
        close_q4_mtp();
        return;
    }

    size_t off = 8;
    g_q4.mtp.pre_fce = (const float *)(mp + off); off += (size_t)Q4_D * 4;
    g_q4.mtp.pre_fch = (const float *)(mp + off); off += (size_t)Q4_HC_D * 4;
    uint32_t l5[5];
    memcpy(l5, mp + off, 20); off += 20;
    if (off + (size_t)l5[0] + l5[1] + l5[2] + l5[3] + l5[4] + (256 * 2 + 128 * 2) * 4 + 24 > msz) {
        close_q4_mtp();
        return;
    }
    parse_q4_mat(mp + off, &g_q4.mtp.fce);         off += l5[0];
    parse_q4_mat(mp + off, &g_q4.mtp.fch);         off += l5[1];
    parse_q4_hc(mp + off, 1, &g_q4.mtp.attn_hc);   off += l5[2];
    parse_q4_hc(mp + off, 1, &g_q4.mtp.mlp_hc);    off += l5[3];
    parse_q4_hc(mp + off, 0, &g_q4.mtp.final_hc);  off += l5[4];

    g_q4.mtp.qn     = (const float *)(mp + off); off += 256 * 4;
    g_q4.mtp.kn     = (const float *)(mp + off); off += 256 * 4;
    g_q4.mtp.idx_qn = (const float *)(mp + off); off += 128 * 4;
    g_q4.mtp.idx_kn = (const float *)(mp + off); off += 128 * 4;
    uint32_t l6[6];
    memcpy(l6, mp + off, 24); off += 24;
    if (off + (size_t)l6[0] + l6[1] + l6[2] + l6[3] + l6[4] + l6[5] > msz) {
        close_q4_mtp();
        return;
    }
    parse_q4_mat(mp + off, &g_q4.mtp.q);      off += l6[0];
    parse_q4_mat(mp + off, &g_q4.mtp.k);      off += l6[1];
    parse_q4_mat(mp + off, &g_q4.mtp.v);      off += l6[2];
    parse_q4_mat(mp + off, &g_q4.mtp.o);      off += l6[3];
    parse_q4_mat(mp + off, &g_q4.mtp.idx_qk); off += l6[4];
    parse_q4_moe_tail(mp + off, &g_q4.mtp.moe);
    g_q4.mtp.loaded = 1;

    hg_mtp_desc_t mdesc;
    memset(&mdesc, 0, sizeof(mdesc));
    mdesc.pre_fc_norm_emb = g_q4.mtp.pre_fce;
    mdesc.pre_fc_norm_hid = g_q4.mtp.pre_fch;
    mdesc.fc_emb          = q4_to_hg_mat(&g_q4.mtp.fce);
    mdesc.fc_hid          = q4_to_hg_mat(&g_q4.mtp.fch);
    mdesc.final_hc_norm   = g_q4.mtp.final_hc.hc_norm;
    mdesc.final_hc_dn     = q4_to_hg_mat(&g_q4.mtp.final_hc.dn);
    mdesc.final_hc_up     = q4_to_hg_mat(&g_q4.mtp.final_hc.up);

    hg_layer_desc_t *DL = &mdesc.layer;
    DL->seq_kind           = HG_SEQ_GQA;
    DL->ffn_kind           = HG_FFN_MOE;
    DL->attn_hc_norm       = g_q4.mtp.attn_hc.hc_norm;
    DL->attn_hc_inj        = g_q4.mtp.attn_hc.inj_w;
    DL->attn_hc_dn         = q4_to_hg_mat(&g_q4.mtp.attn_hc.dn);
    DL->attn_hc_up         = q4_to_hg_mat(&g_q4.mtp.attn_hc.up);
    DL->mlp_hc_norm        = g_q4.mtp.mlp_hc.hc_norm;
    DL->mlp_hc_inj         = g_q4.mtp.mlp_hc.inj_w;
    DL->mlp_hc_dn          = q4_to_hg_mat(&g_q4.mtp.mlp_hc.dn);
    DL->mlp_hc_up          = q4_to_hg_mat(&g_q4.mtp.mlp_hc.up);
    DL->n_heads            = 16u;
    DL->n_kv_heads         = 2u;
    DL->head_dim           = 256u;
    DL->rot_dim            = 64u;
    DL->has_attn_gate      = 1;
    DL->attn_scale         = 1.0f / 16.0f;
    DL->qn                 = g_q4.mtp.qn;
    DL->kn                 = g_q4.mtp.kn;
    DL->q                  = q4_to_hg_mat(&g_q4.mtp.q);
    DL->k                  = q4_to_hg_mat(&g_q4.mtp.k);
    DL->v                  = q4_to_hg_mat(&g_q4.mtp.v);
    DL->o                  = q4_to_hg_mat(&g_q4.mtp.o);
    DL->has_qsa_indexer    = 1;
    DL->qsa_n_heads        = 4u;
    DL->qsa_head_dim       = 128u;
    DL->qsa_budget         = g_q4.qsa_budget;
    DL->qsa_compress_ratio = g_q4.qsa_comp_ratio;
    DL->qsa_qn             = g_q4.mtp.idx_qn;
    DL->qsa_kn             = g_q4.mtp.idx_kn;
    DL->qsa_qk_proj        = q4_to_hg_mat(&g_q4.mtp.idx_qk);
    DL->n_experts_routed   = g_q4.mtp.moe.k_cached;
    DL->n_experts_stored   = g_q4.mtp.ex.k_exp;
    DL->top_k              = Q4_TOP_K;
    DL->moe_in_dim         = Q4_D;
    DL->moe_ffn_dim        = Q4_MOE_INT;
    DL->shared_ffn_dim     = Q4_MOE_INT;
    DL->exp_stride         = g_q4.mtp.ex.exp_stride;
    DL->up_tiles_off       = 32768u;
    DL->dn_blob_off        = 1081344u;
    DL->router_mode        = 0;
    DL->up_act_mode        = 1;
    DL->sh_act_mode        = 1;
    DL->bf16_round         = 0;
    DL->has_latent_proj    = 0;
    DL->routed_scale       = 1.0f;
    DL->gate_w             = g_q4.mtp.moe.gate_w;
    DL->sh_g               = g_q4.mtp.moe.sh_g;
    DL->pre_diag_up        = g_q4.mtp.ex.pre_diag_up;
    DL->exp_base           = g_q4.mtp.ex.exp_base;
    DL->sh_up              = q4_to_hg_mat(&g_q4.mtp.moe.sh_w13);
    DL->sh_dn              = q4_to_hg_mat(&g_q4.mtp.moe.sh_dn);

    if (hg_cuda_dispatch_engine_init_mtp(g_q4.gpu_ctx, &mdesc, (size_t)800 << 20)) {
        g_q4.mtp.gpu_active = 1;
    } else {
        close_q4_mtp();
    }
}

Q4_API int qwen4_hg4_is_gpu_resident(void) {
    return g_q4.gpu_ctx != NULL ? 1 : 0;
}

Q4_API int qwen4_hg4_has_mtp(void) {
    return (g_q4.ready && g_q4.gpu_ctx != NULL && g_q4.mtp.gpu_active && q4_mtp_env_enabled()) ? 1 : 0;
}

Q4_API void qwen4_hg4_cache_reset(void) {
    g_q4.cache_len = 0;
    g_q4.mtp.has_bonus_pending = 0;
    for (int s = 0; s < Q4_MAX_SLOTS; s++) {
        g_q4.ple.slot_hist[s][0] = g_q4.eos_token_id;
        g_q4.ple.slot_hist[s][1] = g_q4.eos_token_id;
    }
    memset(g_q4.cpu_last_hidden, 0, sizeof(g_q4.cpu_last_hidden));
    if (g_q4.gpu_ctx) {
        hg_cuda_dispatch_engine_reset(g_q4.gpu_ctx);
        return;
    }
    if (g_q4.ple.cpu_conv_hist) memset(g_q4.ple.cpu_conv_hist, 0, 9 * Q4_HC_D * sizeof(float));
    for (int l = 0; l < g_q4.n_layers; l++) {
        if (g_q4.layers[l].gdn_state) memset(g_q4.layers[l].gdn_state, 0, 32 * 128 * 128 * sizeof(float));
        if (g_q4.layers[l].conv_hist) memset(g_q4.layers[l].conv_hist, 0, 3 * 8192 * sizeof(float));
    }
}

Q4_API int qwen4_hg4_save_prefix(void) {
    if (!g_q4.ready || g_q4.cache_len <= 0 || !g_q4.gpu_ctx) return 0;
    if (!hg_cuda_dispatch_engine_save_prefix(g_q4.gpu_ctx, g_q4.cache_len)) return 0;
    g_q4.snap_len = g_q4.cache_len;
    g_q4.snap_ple_hist[0] = g_q4.ple.slot_hist[0][0];
    g_q4.snap_ple_hist[1] = g_q4.ple.slot_hist[0][1];
    return g_q4.snap_len;
}

Q4_API int qwen4_hg4_restore_prefix(int prefix_len) {
    if (!g_q4.ready || prefix_len <= 0 || g_q4.snap_len != prefix_len || !g_q4.gpu_ctx) return 0;
    if (!hg_cuda_dispatch_engine_restore_prefix(g_q4.gpu_ctx, prefix_len)) return 0;
    g_q4.cache_len = prefix_len;
    g_q4.mtp.has_bonus_pending = 0;
    g_q4.ple.slot_hist[0][0] = g_q4.snap_ple_hist[0];
    g_q4.ple.slot_hist[0][1] = g_q4.snap_ple_hist[1];
    return prefix_len;
}

Q4_API int qwen4_hg4_save_session(void) {
    if (!g_q4.ready || g_q4.cache_len <= 0 || !g_q4.gpu_ctx) return 0;
    if (!hg_cuda_dispatch_engine_save_session(g_q4.gpu_ctx, g_q4.cache_len)) return 0;
    g_q4.sess_snap_len = g_q4.cache_len;
    g_q4.sess_ple_hist[0] = g_q4.ple.slot_hist[0][0];
    g_q4.sess_ple_hist[1] = g_q4.ple.slot_hist[0][1];
    return g_q4.sess_snap_len;
}

Q4_API int qwen4_hg4_restore_session(int session_len) {
    if (!g_q4.ready || session_len <= 0 || g_q4.sess_snap_len != session_len || !g_q4.gpu_ctx) return 0;
    if (!hg_cuda_dispatch_engine_restore_session(g_q4.gpu_ctx, session_len)) return 0;
    g_q4.cache_len = session_len;
    g_q4.mtp.has_bonus_pending = 0;
    g_q4.ple.slot_hist[0][0] = g_q4.sess_ple_hist[0];
    g_q4.ple.slot_hist[0][1] = g_q4.sess_ple_hist[1];
    return session_len;
}

Q4_API int qwen4_hg4_init(const char *hg4_dir) {
    if (g_q4.ready && strcmp(g_q4.loaded_dir, hg4_dir) == 0) return 0;

    const char *ctx_env = getenv("CLOVER_QWEN4_CTX");
    int req_ctx = ctx_env ? atoi(ctx_env) : 32768;
    if (req_ctx < 4096) req_ctx = 4096;
    if (req_ctx > 1048576) req_ctx = 1048576;
    g_q4.max_seq = req_ctx;

    char path[1024];
    snprintf(path, sizeof(path), "%s/meta.bin", hg4_dir);
    if (q4_mmap_open(path, &g_q4.meta_mf) != 0) return -1;
    const uint8_t *mp = (const uint8_t *)g_q4.meta_mf.ptr;
    if (memcmp(mp, "Q4HG", 4) != 0) return -2;

    uint32_t hdr[6];
    memcpy(hdr, mp + 4, 24);
    g_q4.n_layers       = (int)hdr[1];
    g_q4.eos_token_id   = (int)hdr[3];
    g_q4.qsa_budget     = hdr[4];
    g_q4.qsa_comp_ratio = hdr[5];
    if (g_q4.n_layers <= 0 || g_q4.n_layers > Q4_MAX_LAYERS) return -3;

    size_t moff = 28;
    memcpy(g_q4.lut16_u8, mp + moff, 16); moff += 16;
    memcpy(g_q4.inv_freq, mp + moff, 32 * 4); moff += 32 * 4;
    for (int i = 0; i < 16; i++) g_q4.lut16_s8_f[i] = (float)((int)g_q4.lut16_u8[i] - 128);

    uint32_t len_fhc = 0;
    memcpy(&len_fhc, mp + moff, 4); moff += 4;
    parse_q4_hc(mp + moff, 0, &g_q4.final_hc);

    snprintf(path, sizeof(path), "%s/embed_tokens.hg4", hg4_dir);
    if (q4_mmap_open(path, &g_q4.emb_mf) != 0) return -4;
    parse_q4_mat((const uint8_t *)g_q4.emb_mf.ptr, &g_q4.emb_mat);

    snprintf(path, sizeof(path), "%s/lm_head.hg4", hg4_dir);
    if (q4_mmap_open(path, &g_q4.lm_mf) != 0) return -5;
    parse_q4_mat((const uint8_t *)g_q4.lm_mf.ptr, &g_q4.lm_mat);

    /* Layer 1 PLE (`ple_layer_01.hg4` + `ple_part_0..7.hg4`) */
    snprintf(path, sizeof(path), "%s/ple_layer_01.hg4", hg4_dir);
    if (q4_mmap_open(path, &g_q4.ple.hdr_mf) == 0) {
        const uint8_t *pp = (const uint8_t *)g_q4.ple.hdr_mf.ptr;
        if (memcmp(pp, "Q4PL", 4) != 0) return -6;
        size_t poff = 16;
        memcpy(g_q4.ple.layer_mult, pp + poff, 24);  poff += 24;
        memcpy(g_q4.ple.head_offs,  pp + poff, 128); poff += 128;
        memcpy(g_q4.ple.head_vocs,  pp + poff, 128); poff += 128;
        g_q4.ple.norm_key   = (const float *)(pp + poff); poff += Q4_HC_D * 4;
        g_q4.ple.norm_query = (const float *)(pp + poff); poff += Q4_HC_D * 4;
        g_q4.ple.norm_conv  = (const float *)(pp + poff); poff += Q4_HC_D * 4;
        g_q4.ple.conv_w     = (const float *)(pp + poff); poff += Q4_HC_D * 4 * 4;
        g_q4.ple.pre_diags  = (const float *)(pp + poff); poff += Q4_PLE_SHARDS * 128 * 4;
        uint32_t lk = 0, lv = 0;
        memcpy(&lk, pp + poff, 4); poff += 4;
        memcpy(&lv, pp + poff, 4); poff += 4;
        parse_q4_mat(pp + poff, &g_q4.ple.key_proj); poff += lk;
        parse_q4_mat(pp + poff, &g_q4.ple.val_proj);
        for (int p = 0; p < Q4_PLE_PARTS; p++) {
            snprintf(path, sizeof(path), "%s/ple_part_%d.hg4", hg4_dir, p);
            if (q4_mmap_open(path, &g_q4.ple.part_mfs[p]) != 0) return -(300 + p);
        }
        g_q4.ple.cpu_conv_hist = (float *)calloc(9 * Q4_HC_D, sizeof(float));
        g_q4.ple.present = 1;
    }

    for (int l = 0; l < g_q4.n_layers; l++) {
        q4_layer_t *lyr = &g_q4.layers[l];
        snprintf(path, sizeof(path), "%s/layer_%02d.hg4", hg4_dir, l);
        if (q4_mmap_open(path, &lyr->mf) != 0) return -(100 + l);
        const uint8_t *lp = (const uint8_t *)lyr->mf.ptr;
        uint32_t hdr3[3];
        memcpy(hdr3, lp, 12);
        lyr->kind = hdr3[0];
        size_t loff = 12;
        parse_q4_hc(lp + loff, 1, &lyr->attn_hc); loff += hdr3[1];
        parse_q4_hc(lp + loff, 1, &lyr->mlp_hc);  loff += hdr3[2];

        if (lyr->kind == 0) {
            lyr->conv_w    = (const float *)(lp + loff); loff += 8192 * 4 * 4;
            lyr->a_w       = (const float *)(lp + loff); loff += 32 * Q4_D * 4;
            lyr->b_w       = (const float *)(lp + loff); loff += 32 * Q4_D * 4;
            lyr->neg_exp_A = (const float *)(lp + loff); loff += 32 * 4;
            lyr->dt_bias   = (const float *)(lp + loff); loff += 32 * 4;
            lyr->gdn_norm  = (const float *)(lp + loff); loff += 128 * 4;
            uint32_t l_qkv, l_z, l_out, l_moe;
            memcpy(&l_qkv, lp + loff, 4); loff += 4;
            memcpy(&l_z,   lp + loff, 4); loff += 4;
            memcpy(&l_out, lp + loff, 4); loff += 4;
            memcpy(&l_moe, lp + loff, 4); loff += 4;
            parse_q4_mat(lp + loff, &lyr->qkv); loff += l_qkv;
            parse_q4_mat(lp + loff, &lyr->z);   loff += l_z;
            parse_q4_mat(lp + loff, &lyr->out); loff += l_out;
            parse_q4_moe_tail(lp + loff, &lyr->moe);
            lyr->gdn_state = (float *)calloc(32 * 128 * 128, sizeof(float));
            lyr->conv_hist = (float *)calloc(3 * 8192, sizeof(float));
        } else {
            lyr->qn     = (const float *)(lp + loff); loff += 256 * 4;
            lyr->kn     = (const float *)(lp + loff); loff += 256 * 4;
            lyr->idx_qn = (const float *)(lp + loff); loff += 128 * 4;
            lyr->idx_kn = (const float *)(lp + loff); loff += 128 * 4;
            uint32_t l_q, l_k, l_v, l_o, l_iqk, l_moe;
            memcpy(&l_q,   lp + loff, 4); loff += 4;
            memcpy(&l_k,   lp + loff, 4); loff += 4;
            memcpy(&l_v,   lp + loff, 4); loff += 4;
            memcpy(&l_o,   lp + loff, 4); loff += 4;
            memcpy(&l_iqk, lp + loff, 4); loff += 4;
            memcpy(&l_moe, lp + loff, 4); loff += 4;
            parse_q4_mat(lp + loff, &lyr->q);      loff += l_q;
            parse_q4_mat(lp + loff, &lyr->k);      loff += l_k;
            parse_q4_mat(lp + loff, &lyr->v);      loff += l_v;
            parse_q4_mat(lp + loff, &lyr->o);      loff += l_o;
            parse_q4_mat(lp + loff, &lyr->idx_qk); loff += l_iqk;
            parse_q4_moe_tail(lp + loff, &lyr->moe);
        }

        snprintf(path, sizeof(path), "%s/experts_%02d.hg4", hg4_dir, l);
        if (open_q4_experts(path, &lyr->ex) != 0) return -(200 + l);
    }

    try_init_q4_gpu_mode();
    if (g_q4.gpu_ctx) {
        try_init_q4_mtp(hg4_dir);
    } else {
        int cpu_seq = g_q4.max_seq > 32768 ? 32768 : g_q4.max_seq;
        for (int l = 0; l < g_q4.n_layers; l++) {
            if (g_q4.layers[l].kind == 1) {
                g_q4.layers[l].k_cache_bf16 = (uint16_t *)calloc((size_t)cpu_seq * 512, sizeof(uint16_t));
                g_q4.layers[l].v_cache_bf16 = (uint16_t *)calloc((size_t)cpu_seq * 512, sizeof(uint16_t));
            }
        }
    }

    snprintf(g_q4.loaded_dir, sizeof(g_q4.loaded_dir), "%s", hg4_dir);
    g_q4.ready = 1;
    qwen4_hg4_cache_reset();
    return 0;
}

Q4_API int qwen4_hg4_multi_slot_step(
    const int *ids, const int *slots, const int *pos, int T, int slot_stride,
    const int *out_rows, int n_out, int *out_argmax, float *out_logits
) {
    if (!g_q4.ready || !g_q4.gpu_ctx || T <= 0) return -1;
    int ok = hg_cuda_dispatch_engine_step_slotted(
        g_q4.gpu_ctx, ids, slots, pos, T, slot_stride, out_rows, n_out, out_argmax, NULL, out_logits
    );
    return ok ? 0 : -2;
}

Q4_API int qwen4_hg4_cache_feed(
    const int *token_ids, int n_tokens, float *out_last_hidden, float *out_last_logits
) {
    if (!g_q4.ready || n_tokens <= 0 || g_q4.cache_len + n_tokens > g_q4.max_seq) return -1;
    if (g_q4.gpu_ctx != NULL) {
        int s_slots[256], s_pos[256];
        int *slots = (n_tokens <= 256) ? s_slots : (int *)malloc((size_t)n_tokens * sizeof(int));
        int *pos   = (n_tokens <= 256) ? s_pos   : (int *)malloc((size_t)n_tokens * sizeof(int));
        for (int t = 0; t < n_tokens; t++) { slots[t] = 0; pos[t] = g_q4.cache_len + t; }
        int out_r = n_tokens - 1;
        int n_out = (out_last_hidden || out_last_logits) ? 1 : 0;
        int ok = hg_cuda_dispatch_engine_step_slotted(
            g_q4.gpu_ctx, token_ids, slots, pos, n_tokens, g_q4.max_seq,
            n_out ? &out_r : NULL, n_out, NULL, out_last_hidden, out_last_logits
        );
        if (slots != s_slots) free(slots);
        if (pos != s_pos) free(pos);
        if (!ok) return -2;
        g_q4.cache_len += n_tokens;
        return g_q4.cache_len;
    }

    float *x_hc = (float *)malloc((size_t)n_tokens * Q4_HC_D * sizeof(float));
    for (int t = 0; t < n_tokens; t++) {
        float e_row[Q4_D];
        q4_embed_lookup_row_cpu(token_ids[t], e_row);
        for (int s = 0; s < Q4_HC; s++) memcpy(x_hc + ((size_t)t * Q4_HC + s) * Q4_D, e_row, Q4_D * sizeof(float));
    }
    for (int l = 0; l < g_q4.n_layers; l++) {
        if (l == 1) q4_cpu_step_ple(token_ids, g_q4.cache_len, n_tokens, x_hc);
        q4_cpu_forward_layer(&g_q4.layers[l], x_hc, g_q4.cache_len, n_tokens);
    }
    g_q4.cache_len += n_tokens;

    float h_last[Q4_D];
    q4_cpu_hc_forward(x_hc + (size_t)(n_tokens - 1) * Q4_HC_D, &g_q4.final_hc, h_last, NULL, 1);
    memcpy(g_q4.cpu_last_hidden, h_last, Q4_D * sizeof(float));
    if (out_last_hidden) memcpy(out_last_hidden, h_last, Q4_D * sizeof(float));
    if (out_last_logits) q4_cpu_matmul(&g_q4.lm_mat, h_last, out_last_logits, 1, 0);
    free(x_hc);
    return g_q4.cache_len;
}

Q4_API int qwen4_hg4_embed_lookup_row(int token_id, float *out_emb) {
    if (!g_q4.ready || !out_emb || token_id < 0 || token_id >= Q4_VOCAB) return -1;
    q4_embed_lookup_row_cpu(token_id, out_emb);
    return Q4_D;
}

Q4_API int qwen4_hg4_get_last_hidden(float *out_hidden_2048) {
    if (!g_q4.ready || !out_hidden_2048) return -1;
    if (g_q4.gpu_ctx != NULL) {
        return hg_cuda_dispatch_engine_get_last_hidden(g_q4.gpu_ctx, out_hidden_2048) ? Q4_D : -2;
    }
    memcpy(out_hidden_2048, g_q4.cpu_last_hidden, Q4_D * sizeof(float));
    return Q4_D;
}

/*
 * GPU + CPU Mixed Discrete-ID + Continuous Soft-Embedding + Optional 3D M-RoPE Prefill:
 *   - On GPU (`g_q4.gpu_ctx != NULL`), packs soft vectors (`is_soft[t] != 0` or `token_ids[t] < 0`)
 *     into `C->d_soft_in`, substitutes negative sentinel IDs `-1 - s_idx`, optionally binds
 *     `mrope_pos3` (`[n_tokens, 3]` `[pos_t, pos_h, pos_w]`) + `post_rope_delta`, and executes
 *     at full Tensor-Core prefill speed!
 */
Q4_API int qwen4_hg4_cache_feed_mixed_mrope(
    const int *token_ids,
    const float *soft_embeds,
    const unsigned char *is_soft,
    int n_soft_packed,
    const int *mrope_pos3,
    int post_rope_delta,
    int n_tokens,
    int *out_best_tok,
    float *out_last_hidden,
    float *out_last_logits
) {
    if (!g_q4.ready || n_tokens <= 0 || g_q4.cache_len + n_tokens > g_q4.max_seq) return -1;
    g_q4.mtp.has_bonus_pending = 0;

    if (g_q4.gpu_ctx != NULL) {
        int *eff_ids = (int *)malloc((size_t)n_tokens * sizeof(int));
        int *slots   = (int *)calloc((size_t)n_tokens, sizeof(int));
        int *pos     = (int *)malloc((size_t)n_tokens * sizeof(int));
        if (!eff_ids || !slots || !pos) {
            free(eff_ids); free(slots); free(pos);
            return -2;
        }
        float *packed_soft = NULL;
        int n_soft_upload = 0;
        if (n_soft_packed > 0 && soft_embeds != NULL && is_soft == NULL) {
            /* Caller already encoded negative sentinel IDs `-1 - s_idx` into `token_ids`! */
            for (int t = 0; t < n_tokens; t++) {
                eff_ids[t] = token_ids ? token_ids[t] : 0;
                pos[t]     = g_q4.cache_len + t;
            }
            n_soft_upload = n_soft_packed;
            if (!hg_cuda_dispatch_engine_set_soft_inputs(g_q4.gpu_ctx, soft_embeds, n_soft_upload)) {
                free(eff_ids); free(slots); free(pos);
                return -2;
            }
        } else {
            int s_cnt = 0;
            if (is_soft && soft_embeds) {
                for (int t = 0; t < n_tokens; t++) {
                    if (is_soft[t]) s_cnt++;
                }
            }
            if (s_cnt > 0) {
                if (s_cnt > 4096) {
                    free(eff_ids); free(slots); free(pos);
                    return -3;
                }
                packed_soft = (float *)malloc((size_t)s_cnt * Q4_D * sizeof(float));
                if (!packed_soft) {
                    free(eff_ids); free(slots); free(pos);
                    return -2;
                }
            }
            int cur_s = 0;
            for (int t = 0; t < n_tokens; t++) {
                pos[t] = g_q4.cache_len + t;
                if (is_soft && is_soft[t] && soft_embeds) {
                    memcpy(packed_soft + (size_t)cur_s * Q4_D, soft_embeds + (size_t)t * Q4_D, Q4_D * sizeof(float));
                    eff_ids[t] = -1 - cur_s;
                    cur_s++;
                } else {
                    eff_ids[t] = token_ids ? token_ids[t] : 0;
                }
            }
            n_soft_upload = cur_s;
            if (n_soft_upload > 0 &&
                !hg_cuda_dispatch_engine_set_soft_inputs(g_q4.gpu_ctx, packed_soft, n_soft_upload)) {
                free(packed_soft); free(eff_ids); free(slots); free(pos);
                return -2;
            }
            free(packed_soft);
        }

        if (mrope_pos3 != NULL || post_rope_delta != 0) {
            (void)hg_cuda_dispatch_engine_set_mrope_pos3(g_q4.gpu_ctx, mrope_pos3, n_tokens, post_rope_delta);
        }

        int out_r = n_tokens - 1;
        int want_arg = (out_best_tok != NULL && out_last_logits == NULL) ? 1 : 0;
        int n_out = (want_arg || out_last_hidden || out_last_logits) ? 1 : 0;
        int best_local = 0;
        int ok = hg_cuda_dispatch_engine_step_slotted(
            g_q4.gpu_ctx, eff_ids, slots, pos, n_tokens, g_q4.max_seq,
            n_out ? &out_r : NULL, n_out,
            want_arg ? &best_local : NULL,
            out_last_hidden,
            out_last_logits
        );
        free(eff_ids); free(slots); free(pos);
        if (!ok) return -2;
        if (want_arg && out_best_tok) *out_best_tok = best_local;
        g_q4.cache_len += n_tokens;
        return g_q4.cache_len;
    }

    /* Pure CPU fallback */
    unsigned char *local_mask = NULL;
    float *expanded_soft = NULL;
    const unsigned char *mask_use = is_soft;
    const float *soft_use = soft_embeds;
    if (n_soft_packed > 0 && soft_embeds != NULL && is_soft == NULL && token_ids != NULL) {
        local_mask = (unsigned char *)calloc((size_t)n_tokens, 1);
        expanded_soft = (float *)calloc((size_t)n_tokens * Q4_D, sizeof(float));
        for (int t = 0; t < n_tokens; t++) {
            if (token_ids[t] < 0) {
                int s_idx = -1 - token_ids[t];
                local_mask[t] = 1;
                if (s_idx >= 0 && s_idx < n_soft_packed) {
                    memcpy(expanded_soft + (size_t)t * Q4_D, soft_embeds + (size_t)s_idx * Q4_D, Q4_D * sizeof(float));
                }
            }
        }
        mask_use = local_mask;
        soft_use = expanded_soft;
    }
    int any_soft = 0;
    if (mask_use && soft_use) {
        for (int t = 0; t < n_tokens; t++) {
            if (mask_use[t]) { any_soft = 1; break; }
        }
    }
    float *lg_tmp = (out_best_tok != NULL && out_last_logits == NULL) ? (float *)malloc((size_t)Q4_VOCAB * sizeof(float)) : NULL;
    float *lg_dst = out_last_logits ? out_last_logits : lg_tmp;
    if (!any_soft) {
        int rc = qwen4_hg4_cache_feed(token_ids, n_tokens, out_last_hidden, lg_dst);
        if (rc >= 0 && out_best_tok && lg_dst) {
            int bi = 0; float bv = lg_dst[0];
            for (int v = 1; v < Q4_VOCAB; v++) if (lg_dst[v] > bv) { bv = lg_dst[v]; bi = v; }
            *out_best_tok = bi;
        }
        free(lg_tmp); free(local_mask); free(expanded_soft);
        return rc;
    }

    float *x_hc = (float *)malloc((size_t)n_tokens * Q4_HC_D * sizeof(float));
    for (int t = 0; t < n_tokens; t++) {
        float e_row[Q4_D];
        if (mask_use && mask_use[t] && soft_use) {
            memcpy(e_row, soft_use + (size_t)t * Q4_D, Q4_D * sizeof(float));
        } else {
            q4_embed_lookup_row_cpu(token_ids ? token_ids[t] : 0, e_row);
        }
        for (int s = 0; s < Q4_HC; s++) {
            memcpy(x_hc + ((size_t)t * Q4_HC + s) * Q4_D, e_row, Q4_D * sizeof(float));
        }
    }
    for (int l = 0; l < g_q4.n_layers; l++) {
        if (l == 1) q4_cpu_step_ple_masked(token_ids, mask_use, g_q4.cache_len, n_tokens, x_hc);
        q4_cpu_forward_layer(&g_q4.layers[l], x_hc, g_q4.cache_len, n_tokens);
    }
    g_q4.cache_len += n_tokens;

    float h_last[Q4_D];
    q4_cpu_hc_forward(x_hc + (size_t)(n_tokens - 1) * Q4_HC_D, &g_q4.final_hc, h_last, NULL, 1);
    memcpy(g_q4.cpu_last_hidden, h_last, Q4_D * sizeof(float));
    if (out_last_hidden) memcpy(out_last_hidden, h_last, Q4_D * sizeof(float));
    if (lg_dst) q4_cpu_matmul(&g_q4.lm_mat, h_last, lg_dst, 1, 0);
    if (out_best_tok && lg_dst) {
        int bi = 0; float bv = lg_dst[0];
        for (int v = 1; v < Q4_VOCAB; v++) if (lg_dst[v] > bv) { bv = lg_dst[v]; bi = v; }
        *out_best_tok = bi;
    }
    free(lg_tmp); free(local_mask); free(expanded_soft); free(x_hc);
    return g_q4.cache_len;
}

/*
 * Mixed Discrete-ID + Continuous Soft-Embedding Prefill (`qwen4_hg4_cache_feed_mixed_embeds`):
 *   - Unified GPU + CPU implementation (prevents GPU NULL-cache segfault and preserves exact CPU parity!).
 */
Q4_API int qwen4_hg4_cache_feed_mixed_embeds(
    const int *token_ids,
    const float *soft_embeds,
    const unsigned char *is_soft,
    int n_tokens,
    float *out_last_hidden,
    float *out_last_logits
) {
    return qwen4_hg4_cache_feed_mixed_mrope(
        token_ids, soft_embeds, is_soft, 0, NULL, 0, n_tokens, NULL, out_last_hidden, out_last_logits
    );
}

static int q4_cpu_sample_top64_top_p(
    const float *lg, int V, float temperature, float top_p, uint64_t seed
);

Q4_API int qwen4_hg4_cache_feed_mixed_sample(
    const int *token_ids,
    const float *soft_embeds,
    int n_soft_packed,
    const int *mrope_pos3,
    int post_rope_delta,
    int n_tokens,
    float temperature,
    float top_p,
    uint64_t seed,
    int *out_token
) {
    if (!g_q4.ready || !token_ids || n_tokens <= 0 || !out_token) return -1;
    if (temperature <= 1e-5f || top_p <= 0.0f) {
        return qwen4_hg4_cache_feed_mixed_mrope(
            token_ids, soft_embeds, NULL, n_soft_packed, mrope_pos3, post_rope_delta,
            n_tokens, out_token, NULL, NULL
        );
    }
    if (g_q4.gpu_ctx != NULL &&
        hg_cuda_dispatch_engine_set_sample_params(g_q4.gpu_ctx, temperature, top_p, seed)) {
        int rc = qwen4_hg4_cache_feed_mixed_mrope(
            token_ids, soft_embeds, NULL, n_soft_packed, mrope_pos3, post_rope_delta,
            n_tokens, out_token, NULL, NULL
        );
        if (rc < 0) {
            (void)hg_cuda_dispatch_engine_set_sample_params(g_q4.gpu_ctx, 0.0f, 1.0f, 0ULL);
        }
        return rc;
    }
    float *lg = (float *)malloc((size_t)Q4_VOCAB * sizeof(float));
    if (!lg) return -2;
    int rc = qwen4_hg4_cache_feed_mixed_mrope(
        token_ids, soft_embeds, NULL, n_soft_packed, mrope_pos3, post_rope_delta,
        n_tokens, NULL, NULL, lg
    );
    if (rc >= 0) {
        *out_token = q4_cpu_sample_top64_top_p(lg, Q4_VOCAB, temperature, top_p, seed);
    }
    free(lg);
    return rc;
}

Q4_API int qwen4_hg4_cache_feed_argmax(const int *token_ids, int n_tokens, int *out_best_tok) {
    if (!g_q4.ready || !token_ids || n_tokens <= 0 || !out_best_tok) return -1;
    if (g_q4.cache_len + n_tokens > g_q4.max_seq) return -1;
    if (g_q4.gpu_ctx != NULL) {
        if (n_tokens == 1) {
            int s0 = 0, p0 = g_q4.cache_len, r0 = 0, best = 0;
            if (!hg_cuda_dispatch_engine_step_slotted(
                    g_q4.gpu_ctx, token_ids, &s0, &p0, 1, g_q4.max_seq, &r0, 1, &best, NULL, NULL)) {
                return -2;
            }
            *out_best_tok = best;
            g_q4.cache_len += 1;
            return g_q4.cache_len;
        }
        int s_slots[256], s_pos[256];
        int *slots = (n_tokens <= 256) ? s_slots : (int *)malloc((size_t)n_tokens * sizeof(int));
        int *pos   = (n_tokens <= 256) ? s_pos   : (int *)malloc((size_t)n_tokens * sizeof(int));
        for (int t = 0; t < n_tokens; t++) { slots[t] = 0; pos[t] = g_q4.cache_len + t; }
        int out_r = n_tokens - 1, best = 0;
        int ok = hg_cuda_dispatch_engine_step_slotted(
            g_q4.gpu_ctx, token_ids, slots, pos, n_tokens, g_q4.max_seq, &out_r, 1, &best, NULL, NULL
        );
        if (slots != s_slots) free(slots);
        if (pos != s_pos) free(pos);
        if (!ok) return -2;
        *out_best_tok = best;
        g_q4.cache_len += n_tokens;
        return g_q4.cache_len;
    }

    float *lg = (float *)malloc((size_t)Q4_VOCAB * sizeof(float));
    if (qwen4_hg4_cache_feed(token_ids, n_tokens, NULL, lg) < 0) { free(lg); return -2; }
    int best_id = 0;
    float best_v = lg[0];
    for (int v = 1; v < Q4_VOCAB; v++) {
        if (lg[v] > best_v) { best_v = lg[v]; best_id = v; }
    }
    *out_best_tok = best_id;
    free(lg);
    return g_q4.cache_len;
}

static int q4_cpu_sample_top64_top_p(
    const float *lg, int V, float temperature, float top_p, uint64_t seed
) {
    if (temperature <= 1e-5f || top_p <= 0.0f) {
        int best_id = 0;
        float best_v = lg[0];
        for (int v = 1; v < V; v++) {
            if (lg[v] > best_v) { best_v = lg[v]; best_id = v; }
        }
        return best_id;
    }

    enum { K_TOP = 64 };
    float top_v[K_TOP];
    int   top_i[K_TOP];
    for (int k = 0; k < K_TOP; k++) { top_v[k] = -1e38f; top_i[k] = 0; }

    float floor_v = -1e38f;
    for (int v = 0; v < V; v++) {
        float val = lg[v];
        if (val > floor_v) {
            int pos = K_TOP - 1;
            while (pos > 0 && val > top_v[pos - 1]) {
                top_v[pos] = top_v[pos - 1];
                top_i[pos] = top_i[pos - 1];
                pos--;
            }
            top_v[pos] = val;
            top_i[pos] = v;
            floor_v = top_v[K_TOP - 1];
        }
    }

    int n_valid = (V < K_TOP) ? V : K_TOP;
    float inv_t = 1.0f / temperature;
    float max_v = top_v[0];
    float probs[K_TOP];
    float sum_p = 0.0f;
    for (int k = 0; k < n_valid; k++) {
        float p = expf((top_v[k] - max_v) * inv_t);
        probs[k] = p;
        sum_p += p;
    }
    float inv_sum = 1.0f / (sum_p > 1e-20f ? sum_p : 1.0f);
    float cum = 0.0f;
    int cutoff = n_valid;
    for (int k = 0; k < n_valid; k++) {
        probs[k] *= inv_sum;
        cum += probs[k];
        if (top_p < 1.0f && cum >= top_p) {
            cutoff = k + 1;
            break;
        }
    }

    uint64_t z = seed + 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z = z ^ (z >> 31);
    float u_rand = (float)((z >> 40) & 0xFFFFFFULL) * (1.0f / 16777216.0f);
    float thresh = u_rand * cum;
    float acc = 0.0f;
    for (int k = 0; k < cutoff; k++) {
        acc += probs[k];
        if (thresh <= acc) return top_i[k];
    }
    return top_i[cutoff - 1];
}

Q4_API int qwen4_hg4_cache_feed_sample(
    const int *token_ids, int n_tokens, float temperature, float top_p, uint64_t seed, int *out_token
) {
    if (!g_q4.ready || !token_ids || n_tokens <= 0 || !out_token) return -1;
    if (g_q4.cache_len + n_tokens > g_q4.max_seq) return -1;
    g_q4.mtp.has_bonus_pending = 0;

    if (temperature <= 1e-5f || top_p <= 0.0f) {
        return qwen4_hg4_cache_feed_argmax(token_ids, n_tokens, out_token);
    }

    if (g_q4.gpu_ctx != NULL &&
        hg_cuda_dispatch_engine_set_sample_params(g_q4.gpu_ctx, temperature, top_p, seed)) {
        int rc = qwen4_hg4_cache_feed_argmax(token_ids, n_tokens, out_token);
        if (rc < 0) {
            (void)hg_cuda_dispatch_engine_set_sample_params(g_q4.gpu_ctx, 0.0f, 1.0f, 0ULL);
        }
        return rc;
    }

    float *lg = (float *)malloc((size_t)Q4_VOCAB * sizeof(float));
    if (!lg) return -2;
    if (qwen4_hg4_cache_feed(token_ids, n_tokens, NULL, lg) < 0) {
        free(lg);
        return -2;
    }
    *out_token = q4_cpu_sample_top64_top_p(lg, Q4_VOCAB, temperature, top_p, seed);
    free(lg);
    return g_q4.cache_len;
}

Q4_API int qwen4_hg4_decode_step_mtp(
    int cur_tok, float temperature, float top_p, uint64_t seed,
    int *out_tok0, int *out_tok1, int *out_n_tokens
) {
    if (!g_q4.ready || !out_tok0 || !out_n_tokens) return -1;
    if (g_q4.cache_len + 1 > g_q4.max_seq) return -1;
    g_q4.mtp.has_bonus_pending = 0;

    if (qwen4_hg4_has_mtp() && g_q4.cache_len > 0 && g_q4.cache_len + 2 <= g_q4.max_seq) {
        int64_t eos = (int64_t)g_q4.eos_token_id;
        int64_t prev1 = g_q4.ple.slot_hist[0][1];
        int64_t cur   = (int64_t)cur_tok;
        int64_t hist_after_t0[2];
        if (cur == eos) {
            hist_after_t0[0] = eos;
            hist_after_t0[1] = eos;
        } else {
            hist_after_t0[0] = (prev1 == eos) ? eos : prev1;
            hist_after_t0[1] = cur;
        }

        int t0 = 0, t1 = -1, n_acc = 0;
        if (hg_cuda_dispatch_engine_step_mtp_verify(
                g_q4.gpu_ctx, cur_tok, g_q4.cache_len, g_q4.max_seq,
                temperature, top_p, seed, &t0, &t1, &n_acc)) {
            if (n_acc == 2) {
                g_q4.mtp.last_t0_ple_hist[0] = hist_after_t0[0];
                g_q4.mtp.last_t0_ple_hist[1] = hist_after_t0[1];
                g_q4.mtp.has_bonus_pending   = 1;
                g_q4.cache_len += 2;
                *out_tok0     = t0;
                if (out_tok1) *out_tok1 = t1;
                *out_n_tokens = 2;
                return g_q4.cache_len;
            }
            g_q4.ple.slot_hist[0][0] = hist_after_t0[0];
            g_q4.ple.slot_hist[0][1] = hist_after_t0[1];
            g_q4.cache_len += 1;
            *out_tok0     = t0;
            if (out_tok1) *out_tok1 = -1;
            *out_n_tokens = 1;
            return g_q4.cache_len;
        }
    }

    int single_tok = 0;
    int rc = qwen4_hg4_cache_feed_sample(&cur_tok, 1, temperature, top_p, seed, &single_tok);
    if (rc < 0) return rc;
    *out_tok0     = single_tok;
    if (out_tok1) *out_tok1 = -1;
    *out_n_tokens = 1;
    return rc;
}

Q4_API int qwen4_hg4_rollback_mtp_bonus(void) {
    if (!g_q4.ready || !g_q4.gpu_ctx || !g_q4.mtp.gpu_active || !g_q4.mtp.has_bonus_pending) return 0;
    if (g_q4.cache_len < 2) return 0;
    if (!hg_cuda_dispatch_engine_rollback_mtp_bonus(g_q4.gpu_ctx)) return 0;
    g_q4.ple.slot_hist[0][0]   = g_q4.mtp.last_t0_ple_hist[0];
    g_q4.ple.slot_hist[0][1]   = g_q4.mtp.last_t0_ple_hist[1];
    g_q4.cache_len            -= 1;
    g_q4.mtp.has_bonus_pending = 0;
    return g_q4.cache_len;
}

Q4_API int qwen4_hg4_generate(
    const int *prompt_ids, int prompt_len, int max_new_tokens, int eos_id,
    int *out_gen_ids, double *out_prefill_ms, double *out_decode_ms
) {
    if (!g_q4.ready || prompt_len <= 0 || prompt_len + max_new_tokens >= g_q4.max_seq) return -1;
    qwen4_hg4_cache_reset();
    double t0 = omp_get_wtime();
    int best = 0;
    if (qwen4_hg4_cache_feed_argmax(prompt_ids, prompt_len, &best) < 0) return -1;
    *out_prefill_ms = (omp_get_wtime() - t0) * 1000.0;

    double td0 = omp_get_wtime();
    int gen_n = 0;
    int use_mtp = qwen4_hg4_has_mtp();
    while (gen_n < max_new_tokens) {
        out_gen_ids[gen_n++] = best;
        if (best == eos_id || gen_n >= max_new_tokens) break;
        if (use_mtp && (max_new_tokens - gen_n) >= 2 && g_q4.cache_len + 2 <= g_q4.max_seq) {
            int t0_out = 0, t1_out = -1, n_acc = 0;
            if (qwen4_hg4_decode_step_mtp(best, 0.0f, 1.0f, 0ULL, &t0_out, &t1_out, &n_acc) < 0) break;
            if (n_acc == 2) {
                out_gen_ids[gen_n++] = t0_out;
                if (t0_out == eos_id || gen_n >= max_new_tokens) {
                    (void)qwen4_hg4_rollback_mtp_bonus();
                    break;
                }
                best = t1_out;
            } else {
                best = t0_out;
            }
        } else {
            if (qwen4_hg4_cache_feed_argmax(&best, 1, &best) < 0) break;
        }
    }
    *out_decode_ms = (omp_get_wtime() - td0) * 1000.0;
    return gen_n;
}

Q4_API int qwen4_hg4_reload_conscience_lora(const char *clv_bin, float *out_scale) {
    if (!g_q4.ready || !g_q4.gpu_ctx || !clv_bin || !clv_bin[0]) return 0;
    return hg_cuda_dispatch_engine_reload_conscience_lora(g_q4.gpu_ctx, clv_bin, out_scale);
}

