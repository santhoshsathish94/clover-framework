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
#ifdef _WIN32
#ifndef _WIN32_WINNT
#define _WIN32_WINNT 0x0A00
#endif
#else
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
#define Q4_X86 1
#define Q4_AVX2        __attribute__((target("avx2,fma,f16c")))
#define Q4_AVXVNNI     __attribute__((target("avx2,fma,f16c,avxvnni")))
#define Q4_AVX512VNNI  __attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,avx512vbmi,fma,f16c")))
#else
#define Q4_X86 0
#define Q4_AVX2
#define Q4_AVXVNNI
#define Q4_AVX512VNNI
#endif

#ifdef _WIN32
#ifndef _WIN32_WINNT
#define _WIN32_WINNT 0x0A00
#endif
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <memoryapi.h>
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
    Q4_PANEL_MAX    = 256,
    Q4_PLE_PARTS    = 8,
    Q4_PLE_SHARDS   = 128,
    Q4_PLE_SHARD_R  = 1250028,
    Q4_PLE_PART_R   = 20000448,
    Q4_PLE_STRIDE   = 66,
    /* 3-Tier Storage Hints (`Registers -> RAM -> NVMe SSD`) */
    Q4_MMAP_HOT_TRUNK   = 0, /* Always hot in RAM (`MADV_HUGEPAGE` + `MADV_WILLNEED`, `mlock` on 16G laptop) */
    Q4_MMAP_EXPERTS     = 1, /* `ram` mode: prefaulted in RAM; `laptop16g` mode: OS LRU + sequential `1.55 MB` readahead */
    Q4_MMAP_SPARSE_RAND = 2  /* Sparse random lookup (`ple_part_*`, `embed_tokens`): `MADV_NOHUGEPAGE` + `MADV_RANDOM` */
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

static size_t q4_detect_total_ram_mib(void) {
#ifdef _WIN32
    MEMORYSTATUSEX ms;
    ms.dwLength = sizeof(ms);
    if (GlobalMemoryStatusEx(&ms)) return (size_t)(ms.ullTotalPhys >> 20);
    return 16384;
#else
    long pages = sysconf(_SC_PHYS_PAGES);
    long psize = sysconf(_SC_PAGESIZE);
    if (pages > 0 && psize > 0) return (size_t)(((uint64_t)pages * (uint64_t)psize) >> 20);
    return 16384;
#endif
}

static int q4_resolve_tier_mode(void) {
    const char *env = getenv("CLOVER_TIER_MODE");
    if (env && env[0]) {
        if (strcmp(env, "laptop16g") == 0 || strcmp(env, "laptop") == 0 || strcmp(env, "1") == 0) return 1;
        if (strcmp(env, "ram") == 0 || strcmp(env, "0") == 0) return 0;
    }
    return (q4_detect_total_ram_mib() < 28000u) ? 1 : 0;
}

static int q4_mmap_open_tiered(const char *path, q4_mmap_t *m, int tier_hint, int tier_mode) {
    memset(m, 0, sizeof(*m));
#ifdef _WIN32
    DWORD flags = (tier_hint == Q4_MMAP_SPARSE_RAND) ? FILE_FLAG_RANDOM_ACCESS : FILE_FLAG_SEQUENTIAL_SCAN;
    m->hFile = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING, flags, NULL);
    if (m->hFile == INVALID_HANDLE_VALUE) return -1;
    LARGE_INTEGER sz;
    if (!GetFileSizeEx(m->hFile, &sz)) { CloseHandle(m->hFile); return -1; }
    m->size = (size_t)sz.QuadPart;
    m->hMap = CreateFileMappingA(m->hFile, NULL, PAGE_READONLY, 0, 0, NULL);
    if (!m->hMap) { CloseHandle(m->hFile); return -1; }
    m->ptr = MapViewOfFile(m->hMap, FILE_MAP_READ, 0, 0, 0);
    if (!m->ptr) { CloseHandle(m->hMap); CloseHandle(m->hFile); return -1; }
    if (tier_hint == Q4_MMAP_HOT_TRUNK && tier_mode == 1) {
        (void)VirtualLock(m->ptr, m->size);
    }
    return 0;
#else
    m->fd = open(path, O_RDONLY);
    if (m->fd < 0) return -1;
    struct stat st;
    if (fstat(m->fd, &st) != 0) { close(m->fd); return -1; }
    m->size = (size_t)st.st_size;
    m->ptr = mmap(NULL, m->size, PROT_READ, MAP_PRIVATE, m->fd, 0);
    if (m->ptr == MAP_FAILED) { m->ptr = NULL; close(m->fd); return -1; }

    if (tier_hint == Q4_MMAP_SPARSE_RAND) {
#ifdef MADV_NOHUGEPAGE
        (void)madvise(m->ptr, m->size, MADV_NOHUGEPAGE);
#endif
#ifdef MADV_RANDOM
        (void)madvise(m->ptr, m->size, MADV_RANDOM);
#endif
    } else if (tier_hint == Q4_MMAP_HOT_TRUNK) {
#ifdef MADV_HUGEPAGE
        if (m->size >= (2u << 20)) (void)madvise(m->ptr, m->size, MADV_HUGEPAGE);
#endif
#ifdef MADV_WILLNEED
        (void)madvise(m->ptr, m->size, MADV_WILLNEED);
#endif
        if (tier_mode == 1) {
            (void)mlock(m->ptr, m->size);
        }
    } else {
        if (tier_mode == 0) {
#ifdef MADV_HUGEPAGE
            if (m->size >= (2u << 20)) (void)madvise(m->ptr, m->size, MADV_HUGEPAGE);
#endif
#ifdef MADV_WILLNEED
            (void)madvise(m->ptr, m->size, MADV_WILLNEED);
#endif
        } else {
#ifdef MADV_NORMAL
            (void)madvise(m->ptr, m->size, MADV_NORMAL);
#endif
        }
    }
    return 0;
#endif
}

static int q4_mmap_open(const char *path, q4_mmap_t *m) {
    return q4_mmap_open_tiered(path, m, Q4_MMAP_HOT_TRUNK, 0);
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

static int open_q4_experts(const char *path, q4_experts_t *ex, int tier_mode) {
    if (q4_mmap_open_tiered(path, &ex->mf, Q4_MMAP_EXPERTS, tier_mode) != 0) return -1;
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
    int        isa_tier;  /* 0=Scalar, 1=AVX2, 2=AVX-VNNI, 3=AVX512-VNNI+VBMI */
    int        tier_mode; /* 0=Full RAM (`k3`), 1=Laptop 16GB (`trunks` pinned + `experts` streamed) */
    int        dyn_sched; /* 1=dynamic OpenMP schedule for hybrid P+E laptop CPUs, 0=static for uniform servers */
    char       loaded_dir[1024];
    int        n_layers;
    int        l_start;   /* 2-Laptop Pipeline Split start layer (`0` default) */
    int        l_end;     /* 2-Laptop Pipeline Split end layer (`n_layers` default) */
    int        max_seq;
    int        cache_len;
    int        cpu_rope_delta;
    const int *cpu_cur_mrope_pos3;
    int        snap_len;
    int        snap_rope_delta;
    int64_t    snap_ple_hist[2];
    float     *snap_gdn[Q4_MAX_LAYERS];
    float     *snap_conv[Q4_MAX_LAYERS];
    float     *snap_ple_conv;
    int        sess_snap_len;
    int64_t    sess_ple_hist[2];
    int        eos_token_id;
    uint32_t   qsa_budget, qsa_comp_ratio;
    uint8_t    lut16_u8[16];
    int8_t     lut16_s8[16];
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

    /* Persistent Zero-Malloc Scratch Arena for `T <= Q4_PANEL_MAX (256)` */
    int        scr_ready;
    int8_t    *scr_xq;       /* [Q4_PANEL_MAX * 8192] */
    float     *scr_xsc;      /* [Q4_PANEL_MAX * 64]   */
    int32_t   *scr_xsum;     /* [Q4_PANEL_MAX * 64]   */
    int8_t    *scr_xq2;      /* [Q4_PANEL_MAX * 2048] (secondary MoE shared-expert X_q) */
    float     *scr_xsc2;     /* [Q4_PANEL_MAX * 16]   */
    int32_t   *scr_xsum2;    /* [Q4_PANEL_MAX * 16]   */
    float     *scr_hc_hn;    /* [Q4_PANEL_MAX * 8192] */
    float     *scr_hc_low;   /* [Q4_PANEL_MAX * 256]  */
    float     *scr_hc_up;    /* [Q4_PANEL_MAX * 8192] */
    float     *scr_u;        /* [Q4_PANEL_MAX * 2048] */
    float     *scr_inj;      /* [Q4_PANEL_MAX * 4]    */
    float     *scr_op_out;   /* [Q4_PANEL_MAX * 2048] */
    float     *scr_qkv;      /* [Q4_PANEL_MAX * 8192] */
    float     *scr_mixed;    /* [Q4_PANEL_MAX * 8192] */
    float     *scr_z;        /* [Q4_PANEL_MAX * 4096] */
    float     *scr_y_attn;   /* [Q4_PANEL_MAX * 4096] */
    float     *scr_moe_hid;  /* [9 * Q4_PANEL_MAX * 512]  */
    int8_t    *scr_moe_hq;   /* [9 * Q4_PANEL_MAX * 512]  */
    float     *scr_moe_hsc;  /* [9 * Q4_PANEL_MAX * 4]    */
    int32_t   *scr_moe_hsum; /* [9 * Q4_PANEL_MAX * 4]    */
    float     *scr_moe_ey;   /* [9 * Q4_PANEL_MAX * 2048] */
    float     *scr_xhc;      /* [Q4_PANEL_MAX * 8192] */
    float     *scr_logits;   /* [Q4_VOCAB] */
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
 * 3-Tier Register (`AVX-512 VNNI+VBMI` / `AVX-VNNI` / `AVX2`) + RAM + NVMe `mmap` Execution Engine
 * ============================================================================================================ */

static int cpu_has_vex_avxvnni(void) {
#if Q4_X86
    unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
    if (__get_cpuid_max(0, NULL) >= 7) {
        __cpuid_count(7, 1, eax, ebx, ecx, edx);
        return (eax & (1u << 4)) != 0;
    }
#endif
    return 0;
}

static int detect_q4_isa(void) {
#if Q4_X86
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") &&
        __builtin_cpu_supports("avx512vl") && __builtin_cpu_supports("avx512vnni") &&
        __builtin_cpu_supports("avx512vbmi") && __builtin_cpu_supports("f16c")) {
        return 3;
    }
    /* On Intel hybrid P+E laptops (`i7-1355U` Gracemont E-cores), signed `AVX2 maddubs` (`Tier 1`, 0 bias sub)
     * measured 16% faster than VEX `AVX-VNNI` (`Tier 2`); keep `Tier 2` selectable via `qwen4_hg4_set_isa_tier(2)`. */
    if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") && __builtin_cpu_supports("f16c")) {
        const char *force_vnni = getenv("CLOVER_PREFER_AVXVNNI");
        if (force_vnni && atoi(force_vnni) > 0 && cpu_has_vex_avxvnni()) return 2;
        return 1;
    }
#endif
    return 0;
}

Q4_API const char *qwen4_hg4_isa_name(void) {
    int t = g_q4.ready ? g_q4.isa_tier : detect_q4_isa();
    if (t == 3) return "AVX-512 VNNI+VBMI (16-Row HG4/HG8 + vpermb LUT16 + ZMM GDN)";
    if (t == 2) return "AVX-VNNI+FMA (16-Row HG4/HG8 + vpshufb LUT16 + YMM GDN)";
    if (t == 1) return "AVX2+FMA (16-Row HG4/HG8 + maddubs LUT16 + YMM GDN)";
    return "Scalar C11 (Reference)";
}

Q4_API void qwen4_hg4_set_isa_tier(int tier) {
    int max_hw = detect_q4_isa();
    if (tier < 0 || tier > max_hw) tier = max_hw;
    if (tier == 2 && !cpu_has_vex_avxvnni()) tier = 1;
    g_q4.isa_tier = tier;
}

Q4_API int qwen4_hg4_get_tier_mode(void) {
    return g_q4.tier_mode;
}

static void q4_init_scratch(void) {
    if (g_q4.scr_ready) return;
    g_q4.scr_xq       = (int8_t  *)calloc((size_t)Q4_PANEL_MAX * 8192, sizeof(int8_t));
    g_q4.scr_xsc      = (float   *)calloc((size_t)Q4_PANEL_MAX * 64,   sizeof(float));
    g_q4.scr_xsum     = (int32_t *)calloc((size_t)Q4_PANEL_MAX * 64,   sizeof(int32_t));
    g_q4.scr_xq2      = (int8_t  *)calloc((size_t)Q4_PANEL_MAX * 2048, sizeof(int8_t));
    g_q4.scr_xsc2     = (float   *)calloc((size_t)Q4_PANEL_MAX * 16,   sizeof(float));
    g_q4.scr_xsum2    = (int32_t *)calloc((size_t)Q4_PANEL_MAX * 16,   sizeof(int32_t));
    g_q4.scr_hc_hn    = (float   *)calloc((size_t)Q4_PANEL_MAX * 8192, sizeof(float));
    g_q4.scr_hc_low   = (float   *)calloc((size_t)Q4_PANEL_MAX * 256,  sizeof(float));
    g_q4.scr_hc_up    = (float   *)calloc((size_t)Q4_PANEL_MAX * 8192, sizeof(float));
    g_q4.scr_u        = (float   *)calloc((size_t)Q4_PANEL_MAX * 2048, sizeof(float));
    g_q4.scr_inj      = (float   *)calloc((size_t)Q4_PANEL_MAX * 4,    sizeof(float));
    g_q4.scr_op_out   = (float   *)calloc((size_t)Q4_PANEL_MAX * 2048, sizeof(float));
    g_q4.scr_qkv      = (float   *)calloc((size_t)Q4_PANEL_MAX * 8192, sizeof(float));
    g_q4.scr_mixed    = (float   *)calloc((size_t)Q4_PANEL_MAX * 8192, sizeof(float));
    g_q4.scr_z        = (float   *)calloc((size_t)Q4_PANEL_MAX * 4096, sizeof(float));
    g_q4.scr_y_attn   = (float   *)calloc((size_t)Q4_PANEL_MAX * 4096, sizeof(float));
    g_q4.scr_moe_hid  = (float   *)calloc(9u * Q4_PANEL_MAX * 512,     sizeof(float));
    g_q4.scr_moe_hq   = (int8_t  *)calloc(9u * Q4_PANEL_MAX * 512,     sizeof(int8_t));
    g_q4.scr_moe_hsc  = (float   *)calloc(9u * Q4_PANEL_MAX * 4,       sizeof(float));
    g_q4.scr_moe_hsum = (int32_t *)calloc(9u * Q4_PANEL_MAX * 4,       sizeof(int32_t));
    g_q4.scr_moe_ey   = (float   *)calloc(9u * Q4_PANEL_MAX * 2048,    sizeof(float));
    g_q4.scr_xhc      = (float   *)calloc((size_t)Q4_PANEL_MAX * 8192, sizeof(float));
    g_q4.scr_logits   = (float   *)calloc((size_t)Q4_VOCAB,            sizeof(float));
    g_q4.scr_ready    = 1;
}

static inline float q4_dot_f32(const float *a, const float *b, int n) {
#if Q4_X86
    if (g_q4.isa_tier >= 1) {
        /* Handled by AVX2 target helper below */
    }
#endif
    float s = 0.0f;
    for (int i = 0; i < n; i++) s += a[i] * b[i];
    return s;
}

#if Q4_X86
Q4_AVX2 static inline float q4_dot_f32_avx2(const float *a, const float *b, int n) {
    __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i),     _mm256_loadu_ps(b + i),     s0);
        s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), s1);
    }
    for (; i + 8 <= n; i += 8) {
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s0);
    }
    s0 = _mm256_add_ps(s0, s1);
    __m128 h = _mm_add_ps(_mm256_castps256_ps128(s0), _mm256_extractf128_ps(s0, 1));
    h = _mm_add_ps(h, _mm_movehl_ps(h, h));
    h = _mm_add_ss(h, _mm_shuffle_ps(h, h, 1));
    float out = _mm_cvtss_f32(h);
    for (; i < n; i++) out += a[i] * b[i];
    return out;
}
#endif

static inline float q4_fast_dot(const float *a, const float *b, int n) {
#if Q4_X86
    if (g_q4.isa_tier >= 1) return q4_dot_f32_avx2(a, b, n);
#endif
    return q4_dot_f32(a, b, n);
}

static void q4_rot_quant128_scalar(
    const float *x, const float *pre_diag, int T, int K,
    int8_t *out_xq, float *out_xsc, int32_t *out_xsum, int use_omp
) {
    const int nb = K / 128;
    const float scale_c = 0.08838834764831845f / 127.0f;
    #pragma omp parallel for schedule(static) if (use_omp && T >= 4)
    for (int t = 0; t < T; t++) {
        const float *xt = x + (size_t)t * K;
        int8_t  *xqt = out_xq + (size_t)t * K;
        float   *xst = out_xsc + (size_t)t * nb;
        int32_t *xmt = out_xsum + (size_t)t * nb;
        for (int b = 0; b < nb; b++) {
            float prod[128];
            const float *xb = xt + b * 128;
            const float *pd = pre_diag + b * 128;
            float max_abs = 0.0f;
            for (int i = 0; i < 128; i++) {
                float p = xb[i] * pd[i];
                prod[i] = p;
                float ap = fabsf(p);
                if (ap > max_abs) max_abs = ap;
            }
            int8_t *qd = xqt + b * 128;
            if (max_abs < 1e-12f) {
                xst[b] = 0.0f; xmt[b] = 0; memset(qd, 0, 128);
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
                        rot[j + k] = a + bv; rot[j + h + k] = a - bv;
                    }
                }
            }
            int32_t max_rot = 0;
            for (int i = 0; i < 128; i++) {
                int32_t ar = rot[i] < 0 ? -rot[i] : rot[i];
                if (ar > max_rot) max_rot = ar;
            }
            if (max_rot == 0) {
                xst[b] = 0.0f; xmt[b] = 0; memset(qd, 0, 128);
            } else {
                xst[b] = (in_sc * (float)max_rot) * scale_c;
                float inv_rot = 127.0f / (float)max_rot;
                int32_t ssum = 0;
                for (int i = 0; i < 128; i++) {
                    float qf = (float)rot[i] * inv_rot;
                    if (qf > 127.0f) qf = 127.0f;
                    if (qf < -127.0f) qf = -127.0f;
                    int32_t qi = (int32_t)rint((double)qf);
                    qd[i] = (int8_t)qi;
                    ssum += qi;
                }
                xmt[b] = ssum;
            }
        }
    }
}

#if Q4_X86
Q4_AVX2 static void q4_rot_quant128_avx2(
    const float *x, const float *pre_diag, int T, int K,
    int8_t *out_xq, float *out_xsc, int32_t *out_xsum, int use_omp
) {
    const int nb = K / 128;
    const float scale_c = 0.08838834764831845f / 127.0f;
    const __m256 sign_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    const __m256 vmin_in = _mm256_set1_ps(-2048.0f), vmax_in = _mm256_set1_ps(2048.0f);
    const __m256 vmin_c  = _mm256_set1_ps(-127.0f),  vmax_c  = _mm256_set1_ps(127.0f);
    const __m256i bias80 = _mm256_set1_epi8((char)0x80);
    const __m256i zero   = _mm256_setzero_si256();

    #pragma omp parallel for schedule(static) if (use_omp && T >= 4)
    for (int t = 0; t < T; t++) {
        const float *xt = x + (size_t)t * K;
        int8_t  *xqt = out_xq + (size_t)t * K;
        float   *xst = out_xsc + (size_t)t * nb;
        int32_t *xmt = out_xsum + (size_t)t * nb;

        for (int b = 0; b < nb; b++) {
            float prod[128];
            int32_t rot[128];
            const float *xb = xt + b * 128;
            const float *pd = pre_diag + b * 128;
            __m256 vmax = _mm256_setzero_ps();
            for (int i = 0; i < 128; i += 8) {
                __m256 v = _mm256_mul_ps(_mm256_loadu_ps(xb + i), _mm256_loadu_ps(pd + i));
                _mm256_storeu_ps(prod + i, v);
                vmax = _mm256_max_ps(vmax, _mm256_and_ps(v, sign_mask));
            }
            __m128 m128 = _mm_max_ps(_mm256_castps256_ps128(vmax), _mm256_extractf128_ps(vmax, 1));
            m128 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
            m128 = _mm_max_ss(m128, _mm_shuffle_ps(m128, m128, 1));
            float max_abs = _mm_cvtss_f32(m128);

            int8_t *qd = xqt + b * 128;
            if (max_abs < 1e-12f) {
                xst[b] = 0.0f; xmt[b] = 0; memset(qd, 0, 128);
                continue;
            }
            float in_sc = max_abs * (1.0f / 2048.0f);
            __m256 vinv_in = _mm256_set1_ps(2048.0f / max_abs);
            for (int i = 0; i < 128; i += 8) {
                __m256 vf = _mm256_min_ps(vmax_in, _mm256_max_ps(vmin_in, _mm256_mul_ps(_mm256_loadu_ps(prod + i), vinv_in)));
                __m256i vi = _mm256_cvtps_epi32(vf);
                __m256i a1 = _mm256_shuffle_epi32(vi, 0xA0), b1 = _mm256_shuffle_epi32(vi, 0xF5);
                vi = _mm256_blend_epi32(_mm256_add_epi32(a1, b1), _mm256_sub_epi32(a1, b1), 0xAA);
                __m256i a2 = _mm256_shuffle_epi32(vi, 0x44), b2 = _mm256_shuffle_epi32(vi, 0xEE);
                vi = _mm256_blend_epi32(_mm256_add_epi32(a2, b2), _mm256_sub_epi32(a2, b2), 0xCC);
                __m256i hi = _mm256_permute2x128_si256(vi, vi, 0x11), lo = _mm256_permute2x128_si256(vi, vi, 0x00);
                vi = _mm256_blend_epi32(_mm256_add_epi32(lo, hi), _mm256_sub_epi32(lo, hi), 0xF0);
                _mm256_storeu_si256((__m256i *)(rot + i), vi);
            }
            for (int h = 8; h < 128; h <<= 1) {
                for (int j = 0; j < 128; j += (h << 1)) {
                    for (int k = 0; k < h; k += 8) {
                        __m256i a = _mm256_loadu_si256((const __m256i *)(rot + j + k));
                        __m256i bv = _mm256_loadu_si256((const __m256i *)(rot + j + h + k));
                        _mm256_storeu_si256((__m256i *)(rot + j + k),     _mm256_add_epi32(a, bv));
                        _mm256_storeu_si256((__m256i *)(rot + j + h + k), _mm256_sub_epi32(a, bv));
                    }
                }
            }
            __m256i vimax = _mm256_setzero_si256();
            for (int i = 0; i < 128; i += 8) vimax = _mm256_max_epi32(vimax, _mm256_abs_epi32(_mm256_loadu_si256((const __m256i *)(rot + i))));
            __m128i mi = _mm_max_epi32(_mm256_castsi256_si128(vimax), _mm256_extracti128_si256(vimax, 1));
            mi = _mm_max_epi32(mi, _mm_shuffle_epi32(mi, 0x4E));
            mi = _mm_max_epi32(mi, _mm_shuffle_epi32(mi, 0xB1));
            int32_t max_rot = _mm_cvtsi128_si32(mi);

            if (max_rot == 0) {
                xst[b] = 0.0f; xmt[b] = 0; memset(qd, 0, 128);
            } else {
                xst[b] = (in_sc * (float)max_rot) * scale_c;
                __m256 vinv = _mm256_set1_ps(127.0f / (float)max_rot);
                int64_t tot_u8 = 0;
                for (int half = 0; half < 2; half++) {
                    const int32_t *rh = rot + half * 64;
                    #define Q4_Q8(off) _mm256_cvtps_epi32(_mm256_min_ps(vmax_c, _mm256_max_ps(vmin_c, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_loadu_si256((const __m256i *)(rh + (off)))), vinv))))
                    __m256i i0 = Q4_Q8(0),  i1 = Q4_Q8(8),  i2 = Q4_Q8(16), i3 = Q4_Q8(24);
                    __m256i i4 = Q4_Q8(32), i5 = Q4_Q8(40), i6 = Q4_Q8(48), i7 = Q4_Q8(56);
                    #undef Q4_Q8
                    __m256i b03 = _mm256_permute4x64_epi64(_mm256_packs_epi16(
                        _mm256_permute4x64_epi64(_mm256_packs_epi32(i0, i1), 0xD8),
                        _mm256_permute4x64_epi64(_mm256_packs_epi32(i2, i3), 0xD8)), 0xD8);
                    __m256i b47 = _mm256_permute4x64_epi64(_mm256_packs_epi16(
                        _mm256_permute4x64_epi64(_mm256_packs_epi32(i4, i5), 0xD8),
                        _mm256_permute4x64_epi64(_mm256_packs_epi32(i6, i7), 0xD8)), 0xD8);
                    _mm256_storeu_si256((__m256i *)(qd + half * 64 + 0),  b03);
                    _mm256_storeu_si256((__m256i *)(qd + half * 64 + 32), b47);
                    __m256i sad = _mm256_add_epi64(_mm256_sad_epu8(_mm256_xor_si256(b03, bias80), zero),
                                                   _mm256_sad_epu8(_mm256_xor_si256(b47, bias80), zero));
                    __m128i s128 = _mm_add_epi64(_mm256_castsi256_si128(sad), _mm256_extracti128_si256(sad, 1));
                    tot_u8 += _mm_cvtsi128_si64(s128) + _mm_cvtsi128_si64(_mm_srli_si128(s128, 8));
                }
                xmt[b] = (int32_t)(tot_u8 - 16384LL);
            }
        }
    }
}

/* Tier 3: AVX-512 VNNI+VBMI (`k3` Ryzen 9 7950X3D) — handles BOTH `bits==4` (`vpermb` LUT16) & `bits==8` (direct `u8` load)! */
Q4_AVX512VNNI static void q4_group16_avx512(
    const q4_mat_t *M, const uint8_t *lut16_u8,
    const int8_t *X_q, const float *X_sc, const int32_t *X_sum,
    float *Y, int T, int rg, int fused_swiglu
) {
    const int R = (int)M->R, K = (int)M->K, nb = K / 128;
    const int out_R = fused_swiglu ? (R / 2) : R;
    const size_t b_bytes = (M->bits == 8u) ? 2048u : 1024u;
    const uint8_t *wt = M->tiles + (size_t)rg * (size_t)nb * b_bytes;
    const uint16_t *wsc = M->scales_fp16 + (size_t)rg * (size_t)nb * 16;
    const __m512i vlut = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)lut16_u8));
    const __m512i m0f  = _mm512_set1_epi8(0x0F);

    if (T == 1) {
        __m512 vs = _mm512_setzero_ps();
        for (int b = 0; b < nb; b++) {
            /* 4 independent ZMM accumulators hide Zen 4's 4-cycle `vpdpbusd` RAW latency completely! */
            __m512i acc0 = _mm512_setzero_si512(), acc1 = _mm512_setzero_si512();
            __m512i acc2 = _mm512_setzero_si512(), acc3 = _mm512_setzero_si512();
            const uint8_t *wb = wt + (size_t)b * b_bytes;
            const int32_t *x32 = (const int32_t *)(X_q + b * 128);
            if (M->bits == 8u) {
                for (int s = 0; s < 32; s += 4) {
                    acc0 = _mm512_dpbusd_epi32(acc0, _mm512_loadu_si512((const __m512i *)(wb + (s + 0) * 64)), _mm512_set1_epi32(x32[s + 0]));
                    acc1 = _mm512_dpbusd_epi32(acc1, _mm512_loadu_si512((const __m512i *)(wb + (s + 1) * 64)), _mm512_set1_epi32(x32[s + 1]));
                    acc2 = _mm512_dpbusd_epi32(acc2, _mm512_loadu_si512((const __m512i *)(wb + (s + 2) * 64)), _mm512_set1_epi32(x32[s + 2]));
                    acc3 = _mm512_dpbusd_epi32(acc3, _mm512_loadu_si512((const __m512i *)(wb + (s + 3) * 64)), _mm512_set1_epi32(x32[s + 3]));
                }
            } else {
                for (int s = 0; s < 16; s += 2) {
                    __m512i pk0  = _mm512_loadu_si512((const __m512i *)(wb + (s + 0) * 64));
                    __m512i pk1  = _mm512_loadu_si512((const __m512i *)(wb + (s + 1) * 64));
                    __m512i w0lo = _mm512_permutexvar_epi8(_mm512_and_si512(pk0, m0f), vlut);
                    __m512i w0hi = _mm512_permutexvar_epi8(_mm512_and_si512(_mm512_srli_epi16(pk0, 4), m0f), vlut);
                    __m512i w1lo = _mm512_permutexvar_epi8(_mm512_and_si512(pk1, m0f), vlut);
                    __m512i w1hi = _mm512_permutexvar_epi8(_mm512_and_si512(_mm512_srli_epi16(pk1, 4), m0f), vlut);
                    acc0 = _mm512_dpbusd_epi32(acc0, w0lo, _mm512_set1_epi32(x32[2 * s + 0]));
                    acc1 = _mm512_dpbusd_epi32(acc1, w0hi, _mm512_set1_epi32(x32[2 * s + 1]));
                    acc2 = _mm512_dpbusd_epi32(acc2, w1lo, _mm512_set1_epi32(x32[2 * s + 2]));
                    acc3 = _mm512_dpbusd_epi32(acc3, w1hi, _mm512_set1_epi32(x32[2 * s + 3]));
                }
            }
            __m512i acc = _mm512_add_epi32(_mm512_add_epi32(acc0, acc1), _mm512_add_epi32(acc2, acc3));
            acc = _mm512_sub_epi32(acc, _mm512_set1_epi32(128 * X_sum[b]));
            __m512 vws = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(wsc + b * 16)));
            vs = _mm512_add_ps(vs, _mm512_mul_ps(_mm512_cvtepi32_ps(acc), _mm512_mul_ps(vws, _mm512_set1_ps(X_sc[b]))));
        }
        if (fused_swiglu) {
            float sv[16];
            _mm512_storeu_ps(sv, vs);
            for (int j = 0; j < 8; j++) Y[rg * 8 + j] = (sv[j] / (1.0f + expf(-sv[j]))) * sv[j + 8];
        } else {
            _mm512_storeu_ps(Y + rg * 16, vs);
        }
        return;
    }

    for (int t0 = 0; t0 < T; t0 += 8) {
        int tblk = (t0 + 8 <= T) ? 8 : (T - t0);
        __m512 vs[8];
        for (int ti = 0; ti < tblk; ti++) vs[ti] = _mm512_setzero_ps();

        for (int b = 0; b < nb; b++) {
            const uint8_t *wb = wt + (size_t)b * b_bytes;
            __m512 vws = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(wsc + b * 16)));
            __m512i acc[8];
            for (int ti = 0; ti < tblk; ti++) acc[ti] = _mm512_setzero_si512();
            if (M->bits == 8u) {
                for (int s = 0; s < 32; s++) {
                    __m512i wu8 = _mm512_loadu_si512((const __m512i *)(wb + s * 64));
                    for (int ti = 0; ti < tblk; ti++) {
                        const int32_t *xp = (const int32_t *)(X_q + (size_t)(t0 + ti) * K + b * 128);
                        acc[ti] = _mm512_dpbusd_epi32(acc[ti], wu8, _mm512_set1_epi32(xp[s]));
                    }
                }
            } else {
                for (int s = 0; s < 16; s++) {
                    __m512i pk  = _mm512_loadu_si512((const __m512i *)(wb + s * 64));
                    __m512i wlo = _mm512_permutexvar_epi8(_mm512_and_si512(pk, m0f), vlut);
                    __m512i whi = _mm512_permutexvar_epi8(_mm512_and_si512(_mm512_srli_epi16(pk, 4), m0f), vlut);
                    for (int ti = 0; ti < tblk; ti++) {
                        const int32_t *xp = (const int32_t *)(X_q + (size_t)(t0 + ti) * K + b * 128);
                        acc[ti] = _mm512_dpbusd_epi32(acc[ti], wlo, _mm512_set1_epi32(xp[2 * s + 0]));
                        acc[ti] = _mm512_dpbusd_epi32(acc[ti], whi, _mm512_set1_epi32(xp[2 * s + 1]));
                    }
                }
            }
            for (int ti = 0; ti < tblk; ti++) {
                int ta = t0 + ti;
                __m512i d32 = _mm512_sub_epi32(acc[ti], _mm512_set1_epi32(128 * X_sum[ta * nb + b]));
                vs[ti] = _mm512_add_ps(vs[ti], _mm512_mul_ps(_mm512_cvtepi32_ps(d32), _mm512_mul_ps(vws, _mm512_set1_ps(X_sc[ta * nb + b]))));
            }
        }
        for (int ti = 0; ti < tblk; ti++) {
            float *yt = Y + (size_t)(t0 + ti) * out_R;
            if (fused_swiglu) {
                float sv[16];
                _mm512_storeu_ps(sv, vs[ti]);
                for (int j = 0; j < 8; j++) yt[rg * 8 + j] = (sv[j] / (1.0f + expf(-sv[j]))) * sv[j + 8];
            } else {
                _mm512_storeu_ps(yt + rg * 16, vs[ti]);
            }
        }
    }
}

/* Tier 2: AVX-VNNI (`Intel i7-1355U` 16GB Laptop!) — handles BOTH `bits==4` (`vpshufb` LUT16) & `bits==8` (direct `u8` load)! */
Q4_AVXVNNI static void q4_group16_avxvnni(
    const q4_mat_t *M, const uint8_t *lut16_u8,
    const int8_t *X_q, const float *X_sc, const int32_t *X_sum,
    float *Y, int T, int rg, int fused_swiglu
) {
    const int R = (int)M->R, K = (int)M->K, nb = K / 128;
    const int out_R = fused_swiglu ? (R / 2) : R;
    const size_t b_bytes = (M->bits == 8u) ? 2048u : 1024u;
    const uint8_t *wt = M->tiles + (size_t)rg * (size_t)nb * b_bytes;
    const uint16_t *wsc = M->scales_fp16 + (size_t)rg * (size_t)nb * 16;
    const __m256i vlut = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)lut16_u8));
    const __m256i m0f  = _mm256_set1_epi8(0x0F);

    if (T == 1) {
        __m256 vs0 = _mm256_setzero_ps(), vs1 = _mm256_setzero_ps();
        for (int b = 0; b < nb; b++) {
            const uint8_t *wb = wt + (size_t)b * b_bytes;
            const int32_t *xp = (const int32_t *)(X_q + b * 128);
            /* 4 independent YMM accumulators per half (8 total) break Intel P+E core 5-cycle `vpdpbusd` RAW stalls! */
            __m256i a00 = _mm256_setzero_si256(), a01 = _mm256_setzero_si256(), a02 = _mm256_setzero_si256(), a03 = _mm256_setzero_si256();
            __m256i a10 = _mm256_setzero_si256(), a11 = _mm256_setzero_si256(), a12 = _mm256_setzero_si256(), a13 = _mm256_setzero_si256();
            if (M->bits == 8u) {
                for (int s = 0; s < 32; s += 4) {
                    __m256i x0 = _mm256_set1_epi32(xp[s + 0]), x1 = _mm256_set1_epi32(xp[s + 1]);
                    __m256i x2 = _mm256_set1_epi32(xp[s + 2]), x3 = _mm256_set1_epi32(xp[s + 3]);
                    a00 = _mm256_dpbusd_avx_epi32(a00, _mm256_loadu_si256((const __m256i *)(wb + (s + 0) * 64 + 0)),  x0);
                    a10 = _mm256_dpbusd_avx_epi32(a10, _mm256_loadu_si256((const __m256i *)(wb + (s + 0) * 64 + 32)), x0);
                    a01 = _mm256_dpbusd_avx_epi32(a01, _mm256_loadu_si256((const __m256i *)(wb + (s + 1) * 64 + 0)),  x1);
                    a11 = _mm256_dpbusd_avx_epi32(a11, _mm256_loadu_si256((const __m256i *)(wb + (s + 1) * 64 + 32)), x1);
                    a02 = _mm256_dpbusd_avx_epi32(a02, _mm256_loadu_si256((const __m256i *)(wb + (s + 2) * 64 + 0)),  x2);
                    a12 = _mm256_dpbusd_avx_epi32(a12, _mm256_loadu_si256((const __m256i *)(wb + (s + 2) * 64 + 32)), x2);
                    a03 = _mm256_dpbusd_avx_epi32(a03, _mm256_loadu_si256((const __m256i *)(wb + (s + 3) * 64 + 0)),  x3);
                    a13 = _mm256_dpbusd_avx_epi32(a13, _mm256_loadu_si256((const __m256i *)(wb + (s + 3) * 64 + 32)), x3);
                }
            } else {
                for (int s = 0; s < 16; s += 2) {
                    __m256i p0a = _mm256_loadu_si256((const __m256i *)(wb + (s + 0) * 64 + 0));
                    __m256i p1a = _mm256_loadu_si256((const __m256i *)(wb + (s + 0) * 64 + 32));
                    __m256i p0b = _mm256_loadu_si256((const __m256i *)(wb + (s + 1) * 64 + 0));
                    __m256i p1b = _mm256_loadu_si256((const __m256i *)(wb + (s + 1) * 64 + 32));
                    __m256i x0 = _mm256_set1_epi32(xp[2 * s + 0]), x1 = _mm256_set1_epi32(xp[2 * s + 1]);
                    __m256i x2 = _mm256_set1_epi32(xp[2 * s + 2]), x3 = _mm256_set1_epi32(xp[2 * s + 3]);
                    a00 = _mm256_dpbusd_avx_epi32(a00, _mm256_shuffle_epi8(vlut, _mm256_and_si256(p0a, m0f)), x0);
                    a01 = _mm256_dpbusd_avx_epi32(a01, _mm256_shuffle_epi8(vlut, _mm256_and_si256(_mm256_srli_epi16(p0a, 4), m0f)), x1);
                    a10 = _mm256_dpbusd_avx_epi32(a10, _mm256_shuffle_epi8(vlut, _mm256_and_si256(p1a, m0f)), x0);
                    a11 = _mm256_dpbusd_avx_epi32(a11, _mm256_shuffle_epi8(vlut, _mm256_and_si256(_mm256_srli_epi16(p1a, 4), m0f)), x1);
                    a02 = _mm256_dpbusd_avx_epi32(a02, _mm256_shuffle_epi8(vlut, _mm256_and_si256(p0b, m0f)), x2);
                    a03 = _mm256_dpbusd_avx_epi32(a03, _mm256_shuffle_epi8(vlut, _mm256_and_si256(_mm256_srli_epi16(p0b, 4), m0f)), x3);
                    a12 = _mm256_dpbusd_avx_epi32(a12, _mm256_shuffle_epi8(vlut, _mm256_and_si256(p1b, m0f)), x2);
                    a13 = _mm256_dpbusd_avx_epi32(a13, _mm256_shuffle_epi8(vlut, _mm256_and_si256(_mm256_srli_epi16(p1b, 4), m0f)), x3);
                }
            }
            __m256i sum0 = _mm256_add_epi32(_mm256_add_epi32(a00, a01), _mm256_add_epi32(a02, a03));
            __m256i sum1 = _mm256_add_epi32(_mm256_add_epi32(a10, a11), _mm256_add_epi32(a12, a13));
            __m256i sub  = _mm256_set1_epi32(128 * X_sum[b]);
            __m256 vxsc  = _mm256_set1_ps(X_sc[b]);
            __m256 vws0  = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(wsc + b * 16 + 0)));
            __m256 vws1  = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(wsc + b * 16 + 8)));
            vs0 = _mm256_add_ps(vs0, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(sum0, sub)), _mm256_mul_ps(vws0, vxsc)));
            vs1 = _mm256_add_ps(vs1, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(sum1, sub)), _mm256_mul_ps(vws1, vxsc)));
        }
        if (fused_swiglu) {
            float g8[8], u8[8];
            _mm256_storeu_ps(g8, vs0);
            _mm256_storeu_ps(u8, vs1);
            for (int j = 0; j < 8; j++) Y[rg * 8 + j] = (g8[j] / (1.0f + expf(-g8[j]))) * u8[j];
        } else {
            _mm256_storeu_ps(Y + rg * 16 + 0, vs0);
            _mm256_storeu_ps(Y + rg * 16 + 8, vs1);
        }
        return;
    }

    for (int t0 = 0; t0 < T; t0 += 4) {
        int tblk = (t0 + 4 <= T) ? 4 : (T - t0);
        __m256 vs0[4], vs1[4];
        for (int ti = 0; ti < tblk; ti++) { vs0[ti] = _mm256_setzero_ps(); vs1[ti] = _mm256_setzero_ps(); }

        for (int b = 0; b < nb; b++) {
            const uint8_t *wb = wt + (size_t)b * b_bytes;
            __m256 vws0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(wsc + b * 16 + 0)));
            __m256 vws1 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(wsc + b * 16 + 8)));
            __m256i a0[4], a1[4];
            for (int ti = 0; ti < tblk; ti++) { a0[ti] = _mm256_setzero_si256(); a1[ti] = _mm256_setzero_si256(); }

            if (M->bits == 8u) {
                for (int s = 0; s < 32; s++) {
                    __m256i wu0 = _mm256_loadu_si256((const __m256i *)(wb + s * 64 + 0));
                    __m256i wu1 = _mm256_loadu_si256((const __m256i *)(wb + s * 64 + 32));
                    for (int ti = 0; ti < tblk; ti++) {
                        const int32_t *xp = (const int32_t *)(X_q + (size_t)(t0 + ti) * K + b * 128);
                        __m256i xb = _mm256_set1_epi32(xp[s]);
                        a0[ti] = _mm256_dpbusd_avx_epi32(a0[ti], wu0, xb);
                        a1[ti] = _mm256_dpbusd_avx_epi32(a1[ti], wu1, xb);
                    }
                }
            } else {
                for (int s = 0; s < 16; s++) {
                    __m256i pk0 = _mm256_loadu_si256((const __m256i *)(wb + s * 64 + 0));
                    __m256i pk1 = _mm256_loadu_si256((const __m256i *)(wb + s * 64 + 32));
                    __m256i w0_lo = _mm256_shuffle_epi8(vlut, _mm256_and_si256(pk0, m0f));
                    __m256i w0_hi = _mm256_shuffle_epi8(vlut, _mm256_and_si256(_mm256_srli_epi16(pk0, 4), m0f));
                    __m256i w1_lo = _mm256_shuffle_epi8(vlut, _mm256_and_si256(pk1, m0f));
                    __m256i w1_hi = _mm256_shuffle_epi8(vlut, _mm256_and_si256(_mm256_srli_epi16(pk1, 4), m0f));
                    for (int ti = 0; ti < tblk; ti++) {
                        const int32_t *xp = (const int32_t *)(X_q + (size_t)(t0 + ti) * K + b * 128);
                        __m256i xb0 = _mm256_set1_epi32(xp[2 * s + 0]);
                        __m256i xb1 = _mm256_set1_epi32(xp[2 * s + 1]);
                        a0[ti] = _mm256_dpbusd_avx_epi32(a0[ti], w0_lo, xb0);
                        a0[ti] = _mm256_dpbusd_avx_epi32(a0[ti], w0_hi, xb1);
                        a1[ti] = _mm256_dpbusd_avx_epi32(a1[ti], w1_lo, xb0);
                        a1[ti] = _mm256_dpbusd_avx_epi32(a1[ti], w1_hi, xb1);
                    }
                }
            }
            for (int ti = 0; ti < tblk; ti++) {
                int ta = t0 + ti;
                __m256i sub = _mm256_set1_epi32(128 * X_sum[ta * nb + b]);
                __m256 vxsc = _mm256_set1_ps(X_sc[ta * nb + b]);
                vs0[ti] = _mm256_add_ps(vs0[ti], _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(a0[ti], sub)), _mm256_mul_ps(vws0, vxsc)));
                vs1[ti] = _mm256_add_ps(vs1[ti], _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(a1[ti], sub)), _mm256_mul_ps(vws1, vxsc)));
            }
        }
        for (int ti = 0; ti < tblk; ti++) {
            float *yt = Y + (size_t)(t0 + ti) * out_R;
            if (fused_swiglu) {
                float g8[8], u8[8];
                _mm256_storeu_ps(g8, vs0[ti]);
                _mm256_storeu_ps(u8, vs1[ti]);
                for (int j = 0; j < 8; j++) yt[rg * 8 + j] = (g8[j] / (1.0f + expf(-g8[j]))) * u8[j];
            } else {
                _mm256_storeu_ps(yt + rg * 16 + 0, vs0[ti]);
                _mm256_storeu_ps(yt + rg * 16 + 8, vs1[ti]);
            }
        }
    }
}

/* Tier 1: AVX2+FMA (Older x86 Laptops) — handles BOTH `bits==4` & `bits==8` via `maddubs(abs(w), sign(x, w))`! */
Q4_AVX2 static void q4_group16_avx2(
    const q4_mat_t *M, const int8_t *lut16_s8,
    const int8_t *X_q, const float *X_sc,
    float *Y, int T, int rg, int fused_swiglu
) {
    const int R = (int)M->R, K = (int)M->K, nb = K / 128;
    const int out_R = fused_swiglu ? (R / 2) : R;
    const size_t b_bytes = (M->bits == 8u) ? 2048u : 1024u;
    const uint8_t *wt = M->tiles + (size_t)rg * (size_t)nb * b_bytes;
    const uint16_t *wsc = M->scales_fp16 + (size_t)rg * (size_t)nb * 16;
    const __m256i vlut   = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)lut16_s8));
    const __m256i m0f    = _mm256_set1_epi8(0x0F);
    const __m256i bias80 = _mm256_set1_epi8((char)0x80);
    const __m256i ones16 = _mm256_set1_epi16(1);

    for (int t0 = 0; t0 < T; t0 += 4) {
        int tblk = (t0 + 4 <= T) ? 4 : (T - t0);
        __m256 vs0[4], vs1[4];
        for (int ti = 0; ti < tblk; ti++) { vs0[ti] = _mm256_setzero_ps(); vs1[ti] = _mm256_setzero_ps(); }

        for (int b = 0; b < nb; b++) {
            const uint8_t *wb = wt + (size_t)b * b_bytes;
            __m256 vws0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(wsc + b * 16 + 0)));
            __m256 vws1 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(wsc + b * 16 + 8)));
            __m256i a0[4], a1[4];
            for (int ti = 0; ti < tblk; ti++) { a0[ti] = _mm256_setzero_si256(); a1[ti] = _mm256_setzero_si256(); }

            if (M->bits == 8u) {
                for (int s = 0; s < 32; s++) {
                    __m256i ws0 = _mm256_xor_si256(_mm256_loadu_si256((const __m256i *)(wb + s * 64 + 0)),  bias80);
                    __m256i ws1 = _mm256_xor_si256(_mm256_loadu_si256((const __m256i *)(wb + s * 64 + 32)), bias80);
                    __m256i aw0 = _mm256_abs_epi8(ws0), aw1 = _mm256_abs_epi8(ws1);
                    for (int ti = 0; ti < tblk; ti++) {
                        const int32_t *xp = (const int32_t *)(X_q + (size_t)(t0 + ti) * K + b * 128);
                        __m256i xb = _mm256_set1_epi32(xp[s]);
                        a0[ti] = _mm256_add_epi32(a0[ti], _mm256_madd_epi16(_mm256_maddubs_epi16(aw0, _mm256_sign_epi8(xb, ws0)), ones16));
                        a1[ti] = _mm256_add_epi32(a1[ti], _mm256_madd_epi16(_mm256_maddubs_epi16(aw1, _mm256_sign_epi8(xb, ws1)), ones16));
                    }
                }
            } else {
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
                        const int32_t *xp = (const int32_t *)(X_q + (size_t)(t0 + ti) * K + b * 128);
                        __m256i xb0 = _mm256_set1_epi32(xp[2 * s + 0]);
                        __m256i xb1 = _mm256_set1_epi32(xp[2 * s + 1]);
                        __m256i p0 = _mm256_add_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(aw0_lo, _mm256_sign_epi8(xb0, w0_lo)), ones16),
                                                      _mm256_madd_epi16(_mm256_maddubs_epi16(aw0_hi, _mm256_sign_epi8(xb1, w0_hi)), ones16));
                        __m256i p1 = _mm256_add_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(aw1_lo, _mm256_sign_epi8(xb0, w1_lo)), ones16),
                                                      _mm256_madd_epi16(_mm256_maddubs_epi16(aw1_hi, _mm256_sign_epi8(xb1, w1_hi)), ones16));
                        a0[ti] = _mm256_add_epi32(a0[ti], p0);
                        a1[ti] = _mm256_add_epi32(a1[ti], p1);
                    }
                }
            }
            for (int ti = 0; ti < tblk; ti++) {
                int ta = t0 + ti;
                __m256 vxsc = _mm256_set1_ps(X_sc[ta * nb + b]);
                vs0[ti] = _mm256_add_ps(vs0[ti], _mm256_mul_ps(_mm256_cvtepi32_ps(a0[ti]), _mm256_mul_ps(vws0, vxsc)));
                vs1[ti] = _mm256_add_ps(vs1[ti], _mm256_mul_ps(_mm256_cvtepi32_ps(a1[ti]), _mm256_mul_ps(vws1, vxsc)));
            }
        }
        for (int ti = 0; ti < tblk; ti++) {
            float *yt = Y + (size_t)(t0 + ti) * out_R;
            if (fused_swiglu) {
                float g8[8], u8[8];
                _mm256_storeu_ps(g8, vs0[ti]);
                _mm256_storeu_ps(u8, vs1[ti]);
                for (int j = 0; j < 8; j++) yt[rg * 8 + j] = (g8[j] / (1.0f + expf(-g8[j]))) * u8[j];
            } else {
                _mm256_storeu_ps(yt + rg * 16 + 0, vs0[ti]);
                _mm256_storeu_ps(yt + rg * 16 + 8, vs1[ti]);
            }
        }
    }
}
#endif

static inline void q4_rot_quant128_dispatch(
    const float *x, const float *pre_diag, int T, int K,
    int8_t *out_xq, float *out_xsc, int32_t *out_xsum, int use_omp
) {
#if Q4_X86
    if (g_q4.isa_tier >= 1) {
        q4_rot_quant128_avx2(x, pre_diag, T, K, out_xq, out_xsc, out_xsum, use_omp);
        return;
    }
#endif
    q4_rot_quant128_scalar(x, pre_diag, T, K, out_xq, out_xsc, out_xsum, use_omp);
}

static inline void q4_group16_dispatch(
    const q4_mat_t *M,
    const int8_t *X_q, const float *X_sc, const int32_t *X_sum,
    float *Y, int T, int rg, int swiglu_act
) {
#if Q4_X86
    if (g_q4.isa_tier == 3) {
        q4_group16_avx512(M, g_q4.lut16_u8, X_q, X_sc, X_sum, Y, T, rg, swiglu_act);
        return;
    }
    if (g_q4.isa_tier == 2) {
        q4_group16_avxvnni(M, g_q4.lut16_u8, X_q, X_sc, X_sum, Y, T, rg, swiglu_act);
        return;
    }
    if (g_q4.isa_tier == 1) {
        q4_group16_avx2(M, g_q4.lut16_s8, X_q, X_sc, Y, T, rg, swiglu_act);
        return;
    }
#endif
    /* Scalar fallback (`isa_tier == 0`) */
    const int nb = (int)(M->K / 128);
    const int out_cols = swiglu_act ? (int)(M->R / 2) : (int)M->R;
    for (int t = 0; t < T; t++) {
        float acc[16] = {0};
        for (int b = 0; b < nb; b++) {
            const uint16_t *sc16 = M->scales_fp16 + ((size_t)rg * nb + b) * 16;
            const int8_t *xq = X_q + (size_t)t * M->K + b * 128;
            float xsc = X_sc[t * nb + b];
            if (M->bits == 8u) {
                const uint8_t *tl = M->tiles + ((size_t)rg * nb + b) * 2048;
                for (int r = 0; r < 16; r++) {
                    int32_t isum = 0;
                    for (int s = 0; s < 32; s++) {
                        const uint8_t *sd = tl + s * 64 + r * 4;
                        isum += ((int)sd[0] - 128) * xq[s * 4 + 0] + ((int)sd[1] - 128) * xq[s * 4 + 1]
                              + ((int)sd[2] - 128) * xq[s * 4 + 2] + ((int)sd[3] - 128) * xq[s * 4 + 3];
                    }
                    acc[r] += (float)isum * (q4_fp16_to_f32(sc16[r]) * xsc);
                }
            } else {
                const uint8_t *tl = M->tiles + ((size_t)rg * nb + b) * 1024;
                for (int r = 0; r < 16; r++) {
                    int32_t isum = 0;
                    for (int s = 0; s < 16; s++) {
                        const uint8_t *sr = tl + s * 64 + r * 4;
                        for (int j = 0; j < 4; j++) {
                            uint8_t pk = sr[j];
                            isum += (int)g_q4.lut16_s8[pk & 0x0Fu] * xq[s * 8 + j]
                                  + (int)g_q4.lut16_s8[pk >> 4]    * xq[s * 8 + 4 + j];
                        }
                    }
                    acc[r] += (float)isum * (q4_fp16_to_f32(sc16[r]) * xsc);
                }
            }
        }
        float *yt = Y + (size_t)t * out_cols;
        if (swiglu_act) {
            for (int r = 0; r < 8; r++) yt[rg * 8 + r] = (acc[r] / (1.0f + expf(-acc[r]))) * acc[8 + r];
        } else {
            for (int r = 0; r < 16; r++) yt[rg * 16 + r] = acc[r];
        }
    }
}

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
    const int n_rg = (int)(M->R / 16);
    const int nb   = (int)(M->K / 128);
    int use_scr = (g_q4.scr_ready && T <= Q4_PANEL_MAX && M->K <= 8192u);
    int8_t  *xq   = use_scr ? g_q4.scr_xq   : (int8_t  *)malloc((size_t)T * M->K);
    float   *xsc  = use_scr ? g_q4.scr_xsc  : (float   *)malloc((size_t)T * nb * sizeof(float));
    int32_t *xsum = use_scr ? g_q4.scr_xsum : (int32_t *)malloc((size_t)T * nb * sizeof(int32_t));

    q4_rot_quant128_dispatch(X, M->pre_diag, T, (int)M->K, xq, xsc, xsum, 1);

    if (g_q4.dyn_sched) {
        #pragma omp parallel for schedule(dynamic, 4)
        for (int rg = 0; rg < n_rg; rg++) {
            q4_group16_dispatch(M, xq, xsc, xsum, Y, T, rg, swiglu_act);
        }
    } else {
        #pragma omp parallel for schedule(static)
        for (int rg = 0; rg < n_rg; rg++) {
            q4_group16_dispatch(M, xq, xsc, xsum, Y, T, rg, swiglu_act);
        }
    }

    if (!use_scr) { free(xq); free(xsc); free(xsum); }
}

static void q4_cpu_group_rmsnorm(const float *x, const float *w, float *y, int T, int groups, int gsz) {
    int row_d = groups * gsz;
    #pragma omp parallel for collapse(2) schedule(static) if (T * groups >= 16)
    for (int t = 0; t < T; t++) {
        for (int g = 0; g < groups; g++) {
            const float *xg = x + (size_t)t * row_d + g * gsz;
            const float *wg = w + (size_t)g * gsz;
            float *yg       = y + (size_t)t * row_d + g * gsz;
            float ss = q4_fast_dot(xg, xg, gsz);
            float inv = 1.0f / sqrtf((ss / (float)gsz) + 1e-6f);
            for (int i = 0; i < gsz; i++) yg[i] = xg[i] * inv * wg[i];
        }
    }
}

static void q4_cpu_hc_forward(const float *x_hc, const q4_hc_t *hc, float *out_u, float *out_inj, int T) {
    int use_scr = (g_q4.scr_ready && T <= Q4_PANEL_MAX);
    float *hn  = use_scr ? g_q4.scr_hc_hn  : (float *)malloc((size_t)T * Q4_HC_D * sizeof(float));
    float *low = use_scr ? g_q4.scr_hc_low : (float *)malloc((size_t)T * Q4_HC_LR * sizeof(float));
    float *up  = use_scr ? g_q4.scr_hc_up  : (float *)malloc((size_t)T * Q4_HC_D * sizeof(float));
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
                float sc = q4_fast_dot(hnt, wr, Q4_HC_D) * 0.25f;
                out_inj[t * Q4_HC + s] = 2.0f / (1.0f + expf(-sc));
            }
        }
    }
    if (!use_scr) { free(hn); free(low); free(up); }
}

static void q4_cpu_run_moe(const float *u, float *y_out, int T, const q4_moe_tail_t *mt, const q4_experts_t *ex) {
    /* Fast Fused Single-Team OpenMP Path for `T == 1` Decode (collapses 18 barriers -> 1 team!) */
    if (T == 1 && g_q4.scr_ready) {
        float logits[256];
        #pragma omp parallel for schedule(static)
        for (int e = 0; e < 256; e++) {
            logits[e] = q4_fast_dot(u, mt->gate_w + (size_t)e * Q4_D, Q4_D);
        }
        float mx = logits[0];
        for (int e = 1; e < 256; e++) if (logits[e] > mx) mx = logits[e];
        float probs[256], sp = 0.0f;
        for (int e = 0; e < 256; e++) { probs[e] = expf(logits[e] - mx); sp += probs[e]; }
        for (int e = 0; e < 256; e++) probs[e] /= sp;

        int topk_ids[Q4_TOP_K];
        float topk_w[Q4_TOP_K], w_sum = 0.0f;
        for (int k = 0; k < Q4_TOP_K; k++) {
            int bi = 0;
            for (int e = 1; e < 256; e++) if (probs[e] > probs[bi]) bi = e;
            topk_ids[k] = bi;
            topk_w[k]   = probs[bi];
            w_sum      += probs[bi];
            probs[bi]   = -1.0f;
        }
        for (int k = 0; k < Q4_TOP_K; k++) topk_w[k] /= (w_sum + 1e-12f);

        q4_mat_t gu_m[9], dn_m[9];
#ifdef _WIN32
        WIN32_MEMORY_RANGE_ENTRY win_pf[Q4_TOP_K];
#endif
        for (int k = 0; k < Q4_TOP_K; k++) {
            const uint8_t *ep = ex->exp_base + (size_t)topk_ids[k] * ex->exp_stride;
#ifdef _WIN32
            win_pf[k].VirtualAddress = (PVOID)ep;
            win_pf[k].NumberOfBytes  = (SIZE_T)ex->exp_stride;
#else
#ifdef MADV_WILLNEED
            if (g_q4.tier_mode == 1) (void)madvise((void *)ep, ex->exp_stride, MADV_WILLNEED);
#endif
#endif
            gu_m[k].R = 1024; gu_m[k].K = 2048; gu_m[k].bits = 4;
            gu_m[k].pre_diag = ex->pre_diag_up;
            gu_m[k].scales_fp16 = (const uint16_t *)ep;
            gu_m[k].tiles = ep + 32768;
            parse_q4_mat(ep + 1081344, &dn_m[k]);
        }
#ifdef _WIN32
        static int win_pf_chk = -1;
        if (win_pf_chk < 0) {
            const char *pe = getenv("CLOVER_WIN_PREFETCH");
            win_pf_chk = (pe && atoi(pe) > 0) ? 1 : 0;
        }
        if (g_q4.tier_mode == 1 && win_pf_chk) {
            (void)PrefetchVirtualMemory(GetCurrentProcess(), Q4_TOP_K, win_pf, 0);
        }
#endif
        gu_m[8] = mt->sh_w13;
        dn_m[8] = mt->sh_dn;

        /* Reviewer Rule #1: Quantize `u` separately for routed experts (`ex->pre_diag_up`) and `sh_w13` (`mt->sh_w13.pre_diag`)! */
        q4_rot_quant128_dispatch(u, ex->pre_diag_up,     1, Q4_D, g_q4.scr_xq,  g_q4.scr_xsc,  g_q4.scr_xsum,  0);
        q4_rot_quant128_dispatch(u, mt->sh_w13.pre_diag, 1, Q4_D, g_q4.scr_xq2, g_q4.scr_xsc2, g_q4.scr_xsum2, 0);

        float gdot = q4_fast_dot(u, mt->sh_g, Q4_D);
        float sh_scale = 1.0f / (1.0f + expf(-gdot));

        float   *hid_all  = g_q4.scr_moe_hid;
        int8_t  *hq_all   = g_q4.scr_moe_hq;
        float   *hsc_all  = g_q4.scr_moe_hsc;
        int32_t *hsum_all = g_q4.scr_moe_hsum;
        float   *ey_all   = g_q4.scr_moe_ey;

        #pragma omp parallel
        {
            /* Stage 1: All 9 * 64 = 576 `gate_up` row-groups across 8 routed + 1 shared expert (`dynamic, 8` balances P+E & shared cores!) */
            #pragma omp for schedule(dynamic, 8)
            for (int idx = 0; idx < 9 * 64; idx++) {
                int k = idx >> 6, rg = idx & 63;
                if (k < 8) {
                    q4_group16_dispatch(&gu_m[k], g_q4.scr_xq, g_q4.scr_xsc, g_q4.scr_xsum, hid_all + k * 512, 1, rg, 1);
                } else {
                    q4_group16_dispatch(&gu_m[8], g_q4.scr_xq2, g_q4.scr_xsc2, g_q4.scr_xsum2, hid_all + 8 * 512, 1, rg, 1);
                }
            }
            /* Stage 2: Rotate & quantize each of the 9 `[512]` intermediates (`use_omp = 0`) */
            #pragma omp for schedule(dynamic, 1)
            for (int k = 0; k < 9; k++) {
                q4_rot_quant128_dispatch(hid_all + k * 512, dn_m[k].pre_diag, 1, 512, hq_all + k * 512, hsc_all + k * 4, hsum_all + k * 4, 0);
            }
            /* Stage 3: All 9 * 128 = 1152 `down_proj` row-groups */
            #pragma omp for schedule(dynamic, 8)
            for (int idx = 0; idx < 9 * 128; idx++) {
                int k = idx >> 7, rg = idx & 127;
                q4_group16_dispatch(&dn_m[k], hq_all + k * 512, hsc_all + k * 4, hsum_all + k * 4, ey_all + k * 2048, 1, rg, 0);
            }
            /* Stage 4: Weighted reduction into `y_out[0..2047]` */
            #pragma omp for schedule(static)
            for (int d = 0; d < Q4_D; d++) {
                float acc = ey_all[8 * 2048 + d] * sh_scale;
                for (int k = 0; k < 8; k++) acc += ey_all[k * 2048 + d] * topk_w[k];
                y_out[d] = acc;
            }
        }
        return;
    }

    /* Multi-token Prefill Path (`T > 1`): Vectorized router + expert batching */
    memset(y_out, 0, (size_t)T * Q4_D * sizeof(float));
    int   *topk_ids = (int *)malloc((size_t)T * Q4_TOP_K * sizeof(int));
    float *topk_w   = (float *)malloc((size_t)T * Q4_TOP_K * sizeof(float));

    #pragma omp parallel for schedule(static)
    for (int t = 0; t < T; t++) {
        const float *ut = u + (size_t)t * Q4_D;
        float logits[256], mx = -1e30f;
        for (int e = 0; e < 256; e++) {
            float dot = q4_fast_dot(ut, mt->gate_w + (size_t)e * Q4_D, Q4_D);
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

    /* Pre-quantize `u` ONCE across all `T` tokens for `ex->pre_diag_up`! */
    int use_scr = (g_q4.scr_ready && T <= Q4_PANEL_MAX);
    int8_t  *uxq  = use_scr ? g_q4.scr_xq   : (int8_t  *)malloc((size_t)T * Q4_D);
    float   *uxsc = use_scr ? g_q4.scr_xsc  : (float   *)malloc((size_t)T * 16 * sizeof(float));
    int32_t *uxsm = use_scr ? g_q4.scr_xsum : (int32_t *)malloc((size_t)T * 16 * sizeof(int32_t));
    q4_rot_quant128_dispatch(u, ex->pre_diag_up, T, Q4_D, uxq, uxsc, uxsm, 1);

    for (int t = 0; t < T; t++) {
        float *yt = y_out + (size_t)t * Q4_D;
        const int8_t  *xqt = uxq  + (size_t)t * Q4_D;
        const float   *xst = uxsc + (size_t)t * 16;
        const int32_t *xmt = uxsm + (size_t)t * 16;

        q4_mat_t gu_m[8], dn_m[8];
        for (int k = 0; k < Q4_TOP_K; k++) {
            const uint8_t *ep = ex->exp_base + (size_t)topk_ids[t * Q4_TOP_K + k] * ex->exp_stride;
            gu_m[k].R = 1024; gu_m[k].K = 2048; gu_m[k].bits = 4;
            gu_m[k].pre_diag = ex->pre_diag_up;
            gu_m[k].scales_fp16 = (const uint16_t *)ep;
            gu_m[k].tiles = ep + 32768;
            parse_q4_mat(ep + 1081344, &dn_m[k]);
        }
        float   hid_t[8 * 512], ey_t[8 * 2048];
        int8_t  hq_t[8 * 512];
        float   hsc_t[8 * 4];
        int32_t hsm_t[8 * 4];
        #pragma omp parallel
        {
            #pragma omp for schedule(static)
            for (int idx = 0; idx < 8 * 64; idx++) {
                int k = idx >> 6, rg = idx & 63;
                q4_group16_dispatch(&gu_m[k], xqt, xst, xmt, hid_t + k * 512, 1, rg, 1);
            }
            #pragma omp for schedule(static)
            for (int k = 0; k < 8; k++) {
                q4_rot_quant128_dispatch(hid_t + k * 512, dn_m[k].pre_diag, 1, 512, hq_t + k * 512, hsc_t + k * 4, hsm_t + k * 4, 0);
            }
            #pragma omp for schedule(static)
            for (int idx = 0; idx < 8 * 128; idx++) {
                int k = idx >> 7, rg = idx & 127;
                q4_group16_dispatch(&dn_m[k], hq_t + k * 512, hsc_t + k * 4, hsm_t + k * 4, ey_t + k * 2048, 1, rg, 0);
            }
            #pragma omp for schedule(static)
            for (int d = 0; d < Q4_D; d++) {
                float acc = 0.0f;
                for (int k = 0; k < 8; k++) acc += ey_t[k * 2048 + d] * topk_w[t * Q4_TOP_K + k];
                yt[d] = acc;
            }
        }
    }
    if (!use_scr) { free(uxq); free(uxsc); free(uxsm); }

    float *sh_hid = (float *)malloc((size_t)T * Q4_MOE_INT * sizeof(float));
    float *sh_out = (float *)malloc((size_t)T * Q4_D * sizeof(float));
    q4_cpu_matmul(&mt->sh_w13, u, sh_hid, T, 1);
    q4_cpu_matmul(&mt->sh_dn, sh_hid, sh_out, T, 0);
    for (int t = 0; t < T; t++) {
        float gdot = q4_fast_dot(u + (size_t)t * Q4_D, mt->sh_g, Q4_D);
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

#if Q4_X86
/* Single-Pass Register-Fused `GatedDeltaNet` (`GDN`) 128-State Update (halves 60 MB state memory traffic!) */
Q4_AVX2 static inline float q4_gdn_row128_avx2(float *srow, const float *kf, const float *qf, float dec, float v_val, float b_t) {
    __m256 vdec = _mm256_set1_ps(dec);
    __m256 sr[16], kv[16];
    __m256 rem0 = _mm256_setzero_ps(), rem1 = _mm256_setzero_ps();
    for (int i = 0; i < 16; i += 2) {
        sr[i]     = _mm256_mul_ps(_mm256_loadu_ps(srow + i * 8),     vdec);
        sr[i + 1] = _mm256_mul_ps(_mm256_loadu_ps(srow + i * 8 + 8), vdec);
        kv[i]     = _mm256_loadu_ps(kf + i * 8);
        kv[i + 1] = _mm256_loadu_ps(kf + i * 8 + 8);
        rem0 = _mm256_fmadd_ps(sr[i],     kv[i],     rem0);
        rem1 = _mm256_fmadd_ps(sr[i + 1], kv[i + 1], rem1);
    }
    __m256 rsum = _mm256_add_ps(rem0, rem1);
    __m128 rh = _mm_add_ps(_mm256_castps256_ps128(rsum), _mm256_extractf128_ps(rsum, 1));
    rh = _mm_add_ps(rh, _mm_movehl_ps(rh, rh));
    rh = _mm_add_ss(rh, _mm_shuffle_ps(rh, rh, 1));
    float rem = _mm_cvtss_f32(rh);

    __m256 vdel = _mm256_set1_ps((v_val - rem) * b_t);
    __m256 yv0 = _mm256_setzero_ps(), yv1 = _mm256_setzero_ps();
    for (int i = 0; i < 16; i += 2) {
        sr[i]     = _mm256_fmadd_ps(vdel, kv[i],     sr[i]);
        sr[i + 1] = _mm256_fmadd_ps(vdel, kv[i + 1], sr[i + 1]);
        _mm256_storeu_ps(srow + i * 8,     sr[i]);
        _mm256_storeu_ps(srow + i * 8 + 8, sr[i + 1]);
        yv0 = _mm256_fmadd_ps(sr[i],     _mm256_loadu_ps(qf + i * 8),     yv0);
        yv1 = _mm256_fmadd_ps(sr[i + 1], _mm256_loadu_ps(qf + i * 8 + 8), yv1);
    }
    __m256 ysum = _mm256_add_ps(yv0, yv1);
    __m128 yh = _mm_add_ps(_mm256_castps256_ps128(ysum), _mm256_extractf128_ps(ysum, 1));
    yh = _mm_add_ps(yh, _mm_movehl_ps(yh, yh));
    yh = _mm_add_ss(yh, _mm_shuffle_ps(yh, yh, 1));
    return _mm_cvtss_f32(yh);
}
#endif

static void q4_cpu_forward_layer(q4_layer_t *lyr, float *x_hc, int pos_off, int T) {
    int use_scr = (g_q4.scr_ready && T <= Q4_PANEL_MAX);
    float *u      = use_scr ? g_q4.scr_u      : (float *)malloc((size_t)T * Q4_D * sizeof(float));
    float *inj    = use_scr ? g_q4.scr_inj    : (float *)malloc((size_t)T * Q4_HC * sizeof(float));
    float *op_out = use_scr ? g_q4.scr_op_out : (float *)malloc((size_t)T * Q4_D * sizeof(float));

    q4_cpu_hc_forward(x_hc, &lyr->attn_hc, u, inj, T);

    if (lyr->kind == 0) {
        float *raw_qkv = use_scr ? g_q4.scr_qkv    : (float *)malloc((size_t)T * 8192 * sizeof(float));
        float *mixed   = use_scr ? g_q4.scr_mixed  : (float *)malloc((size_t)T * 8192 * sizeof(float));
        float *z       = use_scr ? g_q4.scr_z      : (float *)malloc((size_t)T * 4096 * sizeof(float));
        float *y_attn  = use_scr ? g_q4.scr_y_attn : (float *)malloc((size_t)T * 4096 * sizeof(float));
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

        float g_sbuf[Q4_PANEL_MAX * 32], b_sbuf[Q4_PANEL_MAX * 32];
        float *g_val    = (T <= Q4_PANEL_MAX) ? g_sbuf : (float *)malloc((size_t)T * 32 * sizeof(float));
        float *beta_val = (T <= Q4_PANEL_MAX) ? b_sbuf : (float *)malloc((size_t)T * 32 * sizeof(float));
        #pragma omp parallel for collapse(2) schedule(static)
        for (int t = 0; t < T; t++) {
            for (int h = 0; h < 32; h++) {
                const float *ut = u + (size_t)t * Q4_D;
                float da = q4_fast_dot(ut, lyr->a_w + (size_t)h * Q4_D, Q4_D);
                float db = q4_fast_dot(ut, lyr->b_w + (size_t)h * Q4_D, Q4_D);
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
                float sq = q4_fast_dot(q_raw, q_raw, 128);
                float sk = q4_fast_dot(k_raw, k_raw, 128);
                float iq = (1.0f / sqrtf(sq + 1e-6f)) * inv_sqrt128;
                float ik = 1.0f / sqrtf(sk + 1e-6f);
                for (int d = 0; d < 128; d++) { qf[d] = q_raw[d] * iq; kf[d] = k_raw[d] * ik; }

                float dec = expf(g_val[t * 32 + vh]);
                float b_t = beta_val[t * 32 + vh];
                float *yt = y_attn + (size_t)t * 4096 + vh * 128;
                for (int vd = 0; vd < 128; vd++) {
                    float *srow = st + vd * 128;
#if Q4_X86
                    if (g_q4.isa_tier >= 1) {
                        yt[vd] = q4_gdn_row128_avx2(srow, kf, qf, dec, v_raw[vd], b_t);
                        continue;
                    }
#endif
                    float rem = 0.0f;
                    for (int kd = 0; kd < 128; kd++) { srow[kd] *= dec; rem += srow[kd] * kf[kd]; }
                    float delta = (v_raw[vd] - rem) * b_t;
                    float yv = 0.0f;
                    for (int kd = 0; kd < 128; kd++) { srow[kd] += delta * kf[kd]; yv += srow[kd] * qf[kd]; }
                    yt[vd] = yv;
                }
                const float *zt = z + (size_t)t * 4096 + vh * 128;
                float ss = q4_fast_dot(yt, yt, 128);
                float inv = 1.0f / sqrtf((ss / 128.0f) + 1e-6f);
                for (int d = 0; d < 128; d++) {
                    float sig_z = 1.0f / (1.0f + expf(-zt[d]));
                    yt[d] = (yt[d] * inv * lyr->gdn_norm[d]) * sig_z;
                }
            }
        }
        q4_cpu_matmul(&lyr->out, y_attn, op_out, T, 0);
        if (!use_scr) { free(raw_qkv); free(mixed); free(z); free(y_attn); }
        if (g_val != g_sbuf) { free(g_val); free(beta_val); }
    } else {
        float *qg     = use_scr ? g_q4.scr_qkv    : (float *)malloc((size_t)T * 8192 * sizeof(float));
        float *k      = use_scr ? g_q4.scr_mixed  : (float *)malloc((size_t)T * 512 * sizeof(float));
        float *v      = (use_scr ? (g_q4.scr_mixed + (size_t)Q4_PANEL_MAX * 512) : (float *)malloc((size_t)T * 512 * sizeof(float)));
        float *y_attn = use_scr ? g_q4.scr_y_attn : (float *)malloc((size_t)T * 4096 * sizeof(float));
        q4_cpu_matmul(&lyr->q, u, qg, T, 0);
        q4_cpu_matmul(&lyr->k, u, k,  T, 0);
        q4_cpu_matmul(&lyr->v, u, v,  T, 0);

        for (int t = 0; t < T; t++) {
            int abs_pos = pos_off + t;
            float cs[32], sn[32];
            for (int d = 0; d < 32; d++) {
                int pos_d;
                if (g_q4.cpu_cur_mrope_pos3 != NULL) {
                    int pt = g_q4.cpu_cur_mrope_pos3[3 * t + 0];
                    int ph = g_q4.cpu_cur_mrope_pos3[3 * t + 1];
                    int pw = g_q4.cpu_cur_mrope_pos3[3 * t + 2];
                    pos_d = ((d % 3) == 1 && d < 33) ? ph : (((d % 3) == 2 && d < 30) ? pw : pt);
                } else {
                    pos_d = abs_pos + g_q4.cpu_rope_delta;
                }
                float ang = (float)pos_d * g_q4.inv_freq[d];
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
        if (!use_scr) { free(qg); free(k); free(v); free(y_attn); }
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

    if (!use_scr) { free(u); free(inj); free(op_out); }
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
    if (open_q4_experts(path_e, &g_q4.mtp.ex, g_q4.tier_mode) != 0) {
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
    g_q4.cpu_rope_delta = 0;
    g_q4.cpu_cur_mrope_pos3 = NULL;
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
    if (!g_q4.ready || g_q4.cache_len <= 0) return 0;
    if (g_q4.gpu_ctx) {
        if (!hg_cuda_dispatch_engine_save_prefix(g_q4.gpu_ctx, g_q4.cache_len)) return 0;
        g_q4.snap_len = g_q4.cache_len;
        g_q4.snap_rope_delta = g_q4.cpu_rope_delta;
        g_q4.snap_ple_hist[0] = g_q4.ple.slot_hist[0][0];
        g_q4.snap_ple_hist[1] = g_q4.ple.slot_hist[0][1];
        return g_q4.snap_len;
    }
    /* Complete CPU Recurrent State Snapshot (`GDN` + `conv_hist` + `PLE` + `RoPE` delta) */
    for (int l = g_q4.l_start; l < g_q4.l_end; l++) {
        if (g_q4.layers[l].kind == 0 && g_q4.layers[l].gdn_state) {
            if (!g_q4.snap_gdn[l])  g_q4.snap_gdn[l]  = (float *)malloc(32 * 128 * 128 * sizeof(float));
            if (!g_q4.snap_conv[l]) g_q4.snap_conv[l] = (float *)malloc(3 * 8192 * sizeof(float));
            memcpy(g_q4.snap_gdn[l],  g_q4.layers[l].gdn_state, 32 * 128 * 128 * sizeof(float));
            memcpy(g_q4.snap_conv[l], g_q4.layers[l].conv_hist, 3 * 8192 * sizeof(float));
        }
    }
    if (g_q4.ple.present && g_q4.ple.cpu_conv_hist) {
        if (!g_q4.snap_ple_conv) g_q4.snap_ple_conv = (float *)malloc(9 * Q4_HC_D * sizeof(float));
        memcpy(g_q4.snap_ple_conv, g_q4.ple.cpu_conv_hist, 9 * Q4_HC_D * sizeof(float));
    }
    g_q4.snap_len = g_q4.cache_len;
    g_q4.snap_rope_delta = g_q4.cpu_rope_delta;
    g_q4.snap_ple_hist[0] = g_q4.ple.slot_hist[0][0];
    g_q4.snap_ple_hist[1] = g_q4.ple.slot_hist[0][1];
    return g_q4.snap_len;
}

Q4_API int qwen4_hg4_restore_prefix(int prefix_len) {
    if (!g_q4.ready || prefix_len <= 0 || g_q4.snap_len != prefix_len) return 0;
    if (g_q4.gpu_ctx) {
        if (!hg_cuda_dispatch_engine_restore_prefix(g_q4.gpu_ctx, prefix_len)) return 0;
        g_q4.cache_len = prefix_len;
        g_q4.cpu_rope_delta = g_q4.snap_rope_delta;
        g_q4.mtp.has_bonus_pending = 0;
        g_q4.ple.slot_hist[0][0] = g_q4.snap_ple_hist[0];
        g_q4.ple.slot_hist[0][1] = g_q4.snap_ple_hist[1];
        return prefix_len;
    }
    #pragma omp parallel for schedule(static)
    for (int l = g_q4.l_start; l < g_q4.l_end; l++) {
        if (g_q4.layers[l].kind == 0 && g_q4.snap_gdn[l] && g_q4.snap_conv[l]) {
            memcpy(g_q4.layers[l].gdn_state, g_q4.snap_gdn[l],  32 * 128 * 128 * sizeof(float));
            memcpy(g_q4.layers[l].conv_hist, g_q4.snap_conv[l], 3 * 8192 * sizeof(float));
        }
    }
    if (g_q4.ple.present && g_q4.ple.cpu_conv_hist && g_q4.snap_ple_conv) {
        memcpy(g_q4.ple.cpu_conv_hist, g_q4.snap_ple_conv, 9 * Q4_HC_D * sizeof(float));
    }
    g_q4.cache_len = prefix_len;
    g_q4.cpu_rope_delta = g_q4.snap_rope_delta;
    g_q4.cpu_cur_mrope_pos3 = NULL;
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

Q4_API int qwen4_hg4_init_range(const char *hg4_dir, int l_start, int l_end) {
    if (g_q4.ready && strcmp(g_q4.loaded_dir, hg4_dir) == 0 &&
        g_q4.l_start == l_start && (l_end <= 0 || g_q4.l_end == l_end)) return 0;

    g_q4.isa_tier  = detect_q4_isa();
    g_q4.tier_mode = q4_resolve_tier_mode();
    const char *dyn_env = getenv("CLOVER_DYN_SCHED");
    g_q4.dyn_sched = (dyn_env && atoi(dyn_env) > 0) ? 1 : (g_q4.isa_tier == 2 ? 1 : 0);

    const char *ctx_env = getenv("CLOVER_QWEN4_CTX");
    int def_ctx = (g_q4.tier_mode == 1) ? 4096 : 32768;
    int req_ctx = ctx_env ? atoi(ctx_env) : def_ctx;
    if (req_ctx < 1024) req_ctx = 1024;
    if (req_ctx > 1048576) req_ctx = 1048576;
    g_q4.max_seq = req_ctx;

    char path[1024];
    snprintf(path, sizeof(path), "%s/meta.bin", hg4_dir);
    if (q4_mmap_open_tiered(path, &g_q4.meta_mf, Q4_MMAP_HOT_TRUNK, g_q4.tier_mode) != 0) return -1;
    const uint8_t *mp = (const uint8_t *)g_q4.meta_mf.ptr;
    if (memcmp(mp, "Q4HG", 4) != 0) return -2;

    uint32_t hdr[6];
    memcpy(hdr, mp + 4, 24);
    g_q4.n_layers       = (int)hdr[1];
    g_q4.eos_token_id   = (int)hdr[3];
    g_q4.qsa_budget     = hdr[4];
    g_q4.qsa_comp_ratio = hdr[5];
    if (g_q4.n_layers <= 0 || g_q4.n_layers > Q4_MAX_LAYERS) return -3;

    if (l_start < 0) l_start = 0;
    if (l_end <= 0 || l_end > g_q4.n_layers) l_end = g_q4.n_layers;
    if (l_start >= l_end) return -3;
    g_q4.l_start = l_start;
    g_q4.l_end   = l_end;
    int is_full_range = (l_start == 0 && l_end == g_q4.n_layers);

    size_t moff = 28;
    memcpy(g_q4.lut16_u8, mp + moff, 16); moff += 16;
    memcpy(g_q4.inv_freq, mp + moff, 32 * 4); moff += 32 * 4;
    for (int i = 0; i < 16; i++) {
        int s8 = (int)g_q4.lut16_u8[i] - 128;
        g_q4.lut16_s8[i]   = (int8_t)s8;
        g_q4.lut16_s8_f[i] = (float)s8;
    }

    uint32_t len_fhc = 0;
    memcpy(&len_fhc, mp + moff, 4); moff += 4;
    parse_q4_hc(mp + moff, 0, &g_q4.final_hc);

    /* Only Stage-0 (`l_start == 0`) needs `embed_tokens.hg4` and Layer-1 `PLE`! */
    if (l_start == 0) {
        snprintf(path, sizeof(path), "%s/embed_tokens.hg4", hg4_dir);
        if (q4_mmap_open_tiered(path, &g_q4.emb_mf, Q4_MMAP_SPARSE_RAND, g_q4.tier_mode) != 0) return -4;
        parse_q4_mat((const uint8_t *)g_q4.emb_mf.ptr, &g_q4.emb_mat);
    }

    /* Only the final stage (`l_end == g_q4.n_layers`) needs `lm_head.hg4`! */
    if (l_end == g_q4.n_layers) {
        snprintf(path, sizeof(path), "%s/lm_head.hg4", hg4_dir);
        if (q4_mmap_open_tiered(path, &g_q4.lm_mf, Q4_MMAP_HOT_TRUNK, g_q4.tier_mode) != 0) return -5;
        parse_q4_mat((const uint8_t *)g_q4.lm_mf.ptr, &g_q4.lm_mat);
    }

    if (l_start <= 1 && 1 < l_end) {
        snprintf(path, sizeof(path), "%s/ple_layer_01.hg4", hg4_dir);
        if (q4_mmap_open_tiered(path, &g_q4.ple.hdr_mf, Q4_MMAP_HOT_TRUNK, g_q4.tier_mode) == 0) {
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
                if (q4_mmap_open_tiered(path, &g_q4.ple.part_mfs[p], Q4_MMAP_SPARSE_RAND, g_q4.tier_mode) != 0) return -(300 + p);
            }
            g_q4.ple.cpu_conv_hist = (float *)calloc(9 * Q4_HC_D, sizeof(float));
            g_q4.ple.present = 1;
        }
    }

    for (int l = l_start; l < l_end; l++) {
        q4_layer_t *lyr = &g_q4.layers[l];
        snprintf(path, sizeof(path), "%s/layer_%02d.hg4", hg4_dir, l);
        if (q4_mmap_open_tiered(path, &lyr->mf, Q4_MMAP_HOT_TRUNK, g_q4.tier_mode) != 0) return -(100 + l);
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
        if (open_q4_experts(path, &lyr->ex, g_q4.tier_mode) != 0) return -(200 + l);
    }

    if (is_full_range) try_init_q4_gpu_mode();
    if (g_q4.gpu_ctx) {
        try_init_q4_mtp(hg4_dir);
    } else {
        q4_init_scratch();
        int cpu_seq = g_q4.max_seq > 32768 ? 32768 : g_q4.max_seq;
        for (int l = l_start; l < l_end; l++) {
            if (g_q4.layers[l].kind == 1) {
                g_q4.layers[l].k_cache_bf16 = (uint16_t *)calloc((size_t)cpu_seq * 512, sizeof(uint16_t));
                g_q4.layers[l].v_cache_bf16 = (uint16_t *)calloc((size_t)cpu_seq * 512, sizeof(uint16_t));
            }
        }
        /* In Full-RAM mode (`k3` >=28 GB), touch every 4 KB page across trunks + `lm_head` + experts so 0 page faults occur mid-decode */
        if (g_q4.tier_mode == 0) {
            volatile uint64_t sink = 0;
            #pragma omp parallel for reduction(+:sink) schedule(dynamic, 1)
            for (int l = l_start - 1; l < l_end; l++) {
                uint64_t acc = 0;
                if (l == l_start - 1) {
                    if (g_q4.lm_mf.ptr) {
                        const uint8_t *p = (const uint8_t *)g_q4.lm_mf.ptr;
                        for (size_t off = 0; off < g_q4.lm_mf.size; off += 4096) acc += p[off];
                    }
                } else {
                    const uint8_t *p1 = (const uint8_t *)g_q4.layers[l].mf.ptr;
                    for (size_t off = 0; off < g_q4.layers[l].mf.size; off += 4096) acc += p1[off];
                    const uint8_t *p2 = (const uint8_t *)g_q4.layers[l].ex.mf.ptr;
                    for (size_t off = 0; off < g_q4.layers[l].ex.mf.size; off += 4096) acc += p2[off];
                }
                sink += acc;
            }
            (void)sink;
        }
    }

    snprintf(g_q4.loaded_dir, sizeof(g_q4.loaded_dir), "%s", hg4_dir);
    g_q4.ready = 1;
    qwen4_hg4_cache_reset();
    return 0;
}

Q4_API int qwen4_hg4_init(const char *hg4_dir) {
    return qwen4_hg4_init_range(hg4_dir, 0, -1);
}

/*
 * 2-Laptop LAN/Wi-Fi `tsock://` Pipeline Stage Forward (`qwen4_hg4_step_stage`):
 *   - Stage A (`l_start == 0`, `l_end == 20`): takes `token_ids[n_tokens]`, runs `embed + PLE + Layers 0..19`,
 *     packs `x_hc` (`[n_tokens * 8192]` -> `16 KB/token` in `BF16`!) into `out_xhc_bf16` for LAN send.
 *   - Stage B (`l_start == 20`, `l_end == 40`): takes `in_xhc_bf16` (`16 KB/token` from LAN), runs `Layers 20..39`
 *     + `final_hc` + `lm_head`, and writes `out_best_tok` (`4 B` int32 to send back to Stage A!).
 */
Q4_API int qwen4_hg4_step_stage(
    const int *token_ids,
    int n_tokens,
    const uint16_t *in_xhc_bf16,
    uint16_t *out_xhc_bf16,
    int *out_best_tok,
    float *out_last_logits
) {
    if (!g_q4.ready || n_tokens <= 0 || g_q4.cache_len + n_tokens > g_q4.max_seq) return -1;
    int done = 0;
    while (done < n_tokens) {
        int step = (n_tokens - done > Q4_PANEL_MAX) ? Q4_PANEL_MAX : (n_tokens - done);
        float *x_hc = g_q4.scr_ready ? g_q4.scr_xhc : (float *)malloc((size_t)step * Q4_HC_D * sizeof(float));
        if (g_q4.l_start == 0) {
            const int *chunk_ids = token_ids + done;
            #pragma omp parallel for schedule(static) if (step >= 4)
            for (int t = 0; t < step; t++) {
                float e_row[Q4_D];
                q4_embed_lookup_row_cpu(chunk_ids[t], e_row);
                for (int s = 0; s < Q4_HC; s++) memcpy(x_hc + ((size_t)t * Q4_HC + s) * Q4_D, e_row, Q4_D * sizeof(float));
            }
        } else {
            const uint16_t *src = in_xhc_bf16 + (size_t)done * Q4_HC_D;
            #pragma omp parallel for schedule(static) if (step * Q4_HC_D >= 16384)
            for (int i = 0; i < step * Q4_HC_D; i++) x_hc[i] = q4_bf16_to_f32(src[i]);
        }

        for (int l = g_q4.l_start; l < g_q4.l_end; l++) {
            if (l == 1 && g_q4.ple.present && token_ids) {
                q4_cpu_step_ple(token_ids + done, g_q4.cache_len, step, x_hc);
            }
            q4_cpu_forward_layer(&g_q4.layers[l], x_hc, g_q4.cache_len, step);
        }

        if (out_xhc_bf16 && g_q4.l_end < g_q4.n_layers) {
            uint16_t *dst = out_xhc_bf16 + (size_t)done * Q4_HC_D;
            #pragma omp parallel for schedule(static) if (step * Q4_HC_D >= 16384)
            for (int i = 0; i < step * Q4_HC_D; i++) dst[i] = q4_f32_to_bf16(x_hc[i]);
        }

        g_q4.cache_len += step;
        done += step;

        if (done == n_tokens && g_q4.l_end == g_q4.n_layers && (out_best_tok || out_last_logits)) {
            float h_last[Q4_D];
            q4_cpu_hc_forward(x_hc + (size_t)(step - 1) * Q4_HC_D, &g_q4.final_hc, h_last, NULL, 1);
            memcpy(g_q4.cpu_last_hidden, h_last, Q4_D * sizeof(float));
            float *lg = out_last_logits ? out_last_logits : g_q4.scr_logits;
            q4_cpu_matmul(&g_q4.lm_mat, h_last, lg, 1, 0);
            if (out_best_tok) {
                int bi = 0; float bv = lg[0];
                for (int v = 1; v < Q4_VOCAB; v++) if (lg[v] > bv) { bv = lg[v]; bi = v; }
                *out_best_tok = bi;
            }
        }
        if (!g_q4.scr_ready) free(x_hc);
    }
    return g_q4.cache_len;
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

    /* Panel-chunked Zero-Malloc CPU Execution (`Q4_PANEL_MAX = 256` tokens per chunk) */
    int done = 0;
    while (done < n_tokens) {
        int step = (n_tokens - done > Q4_PANEL_MAX) ? Q4_PANEL_MAX : (n_tokens - done);
        const int *chunk_ids = token_ids + done;
        float *x_hc = g_q4.scr_ready ? g_q4.scr_xhc : (float *)malloc((size_t)step * Q4_HC_D * sizeof(float));
        #pragma omp parallel for schedule(static) if (step >= 4)
        for (int t = 0; t < step; t++) {
            float e_row[Q4_D];
            q4_embed_lookup_row_cpu(chunk_ids[t], e_row);
            for (int s = 0; s < Q4_HC; s++) memcpy(x_hc + ((size_t)t * Q4_HC + s) * Q4_D, e_row, Q4_D * sizeof(float));
        }
        for (int l = 0; l < g_q4.n_layers; l++) {
            if (l == 1) q4_cpu_step_ple(chunk_ids, g_q4.cache_len, step, x_hc);
            q4_cpu_forward_layer(&g_q4.layers[l], x_hc, g_q4.cache_len, step);
        }
        g_q4.cache_len += step;
        done += step;

        if (done == n_tokens) {
            float h_last[Q4_D];
            q4_cpu_hc_forward(x_hc + (size_t)(step - 1) * Q4_HC_D, &g_q4.final_hc, h_last, NULL, 1);
            memcpy(g_q4.cpu_last_hidden, h_last, Q4_D * sizeof(float));
            if (out_last_hidden) memcpy(out_last_hidden, h_last, Q4_D * sizeof(float));
            if (out_last_logits) q4_cpu_matmul(&g_q4.lm_mat, h_last, out_last_logits, 1, 0);
        }
        if (!g_q4.scr_ready) free(x_hc);
    }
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
    if (!any_soft && mrope_pos3 == NULL && post_rope_delta == 0) {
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
    #pragma omp parallel for schedule(static) if (n_tokens >= 8)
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
    g_q4.cpu_cur_mrope_pos3 = mrope_pos3;
    for (int l = 0; l < g_q4.n_layers; l++) {
        if (l == 1) q4_cpu_step_ple_masked(token_ids, mask_use, g_q4.cache_len, n_tokens, x_hc);
        q4_cpu_forward_layer(&g_q4.layers[l], x_hc, g_q4.cache_len, n_tokens);
    }
    g_q4.cpu_cur_mrope_pos3 = NULL;
    g_q4.cache_len += n_tokens;
    if (mrope_pos3 != NULL || post_rope_delta != 0) {
        g_q4.cpu_rope_delta = post_rope_delta;
    }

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

    float *lg = g_q4.scr_ready ? g_q4.scr_logits : (float *)malloc((size_t)Q4_VOCAB * sizeof(float));
    if (qwen4_hg4_cache_feed(token_ids, n_tokens, NULL, lg) < 0) { if (!g_q4.scr_ready) free(lg); return -2; }
    int best_id = 0;
    float best_v = lg[0];
    for (int v = 1; v < Q4_VOCAB; v++) {
        if (lg[v] > best_v) { best_v = lg[v]; best_id = v; }
    }
    *out_best_tok = best_id;
    if (!g_q4.scr_ready) free(lg);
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

    float *lg = g_q4.scr_ready ? g_q4.scr_logits : (float *)malloc((size_t)Q4_VOCAB * sizeof(float));
    if (!lg) return -2;
    if (qwen4_hg4_cache_feed(token_ids, n_tokens, NULL, lg) < 0) {
        if (!g_q4.scr_ready) free(lg);
        return -2;
    }
    *out_token = q4_cpu_sample_top64_top_p(lg, Q4_VOCAB, temperature, top_p, seed);
    if (!g_q4.scr_ready) free(lg);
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

