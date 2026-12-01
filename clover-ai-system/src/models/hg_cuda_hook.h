/*
 * Optional Runtime `dlopen` Bridge (`hg_cuda_hook.h`) for Clover C11 `HG4/HG2` Engines.
 *
 * Keeps all four C11 engines (`lfm3`, `clover35b`, `nemotron`, `kimi_k31`) 100% buildable with plain
 * `gcc`/`clang` without CUDA headers installed, while automatically dispatching 16-row `HG` matmuls
 * and MoE routed pairs to `libhg_cuda_accel.so` whenever NVIDIA GPUs are available (`CLOVER_CUDA_GPUS`).
 */
#ifndef CLOVER_HG_CUDA_HOOK_H
#define CLOVER_HG_CUDA_HOOK_H

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef _WIN32
#include <dlfcn.h>
#endif

typedef int (*hg_cuda_try_matmul_fn)(
    const uint8_t *h_tiles, const uint16_t *h_scales,
    uint32_t R, uint32_t K, uint32_t bits,
    const int8_t *h_xq, const float *h_xsc,
    float *h_Y, int T, int act_mode
);

typedef int (*hg_cuda_try_matmul_f32_fn)(
    const uint8_t *h_tiles, const uint16_t *h_scales, const float *h_pre_diag,
    uint32_t R, uint32_t K, uint32_t bits,
    const float *h_X, float *h_Y, int T, int act_mode, int *out_argmax
);

typedef int (*hg_cuda_try_moe_pairs_fn)(
    const uint8_t *h_exp_base, uint32_t n_exp_total, size_t exp_stride,
    size_t up_tiles_off, size_t dn_blob_off,
    uint32_t R_up, uint32_t K_up, uint32_t R_dn, uint32_t K_dn,
    uint32_t bits, int act_mode, int bf16_dn_round,
    const int8_t *h_xq, const float *h_xsc, int T,
    const int *h_pair_tok, const int *h_pair_slot, const float *h_pair_w, int n_pairs,
    float *h_out_add
);

typedef int (*hg_cuda_prepin_blob_fn)(const uint8_t *h_base, size_t total_b);

/* Zero-Copy Full-GPU-Resident Universal Transformer / MoE Descriptor (`uhg_gpu_*`) */
typedef struct {
    int            present;
    uint32_t       r_orig, k_orig, r_pad, k_pad, bits;
    const float    *pre_diag;
    const uint16_t *scales_fp16;
    const uint8_t  *tiles;
} uhg_gpu_mat_t;

typedef struct {
    uhg_gpu_mat_t gate, up, down, gate_up;
} uhg_gpu_expert_t;

typedef struct {
    const float      *in_norm, *post_attn_norm, *pre_ffn_norm, *post_ffn_norm;
    const float      *q_bias, *k_bias, *v_bias, *o_bias;
    const float      *q_norm, *k_norm;
    int               q_norm_per_head;
    uhg_gpu_mat_t     q_proj, k_proj, v_proj, qkv_proj, o_proj;
    uhg_gpu_mat_t     gate_proj, up_proj, gate_up_proj, down_proj;
    const float      *router_w, *router_bias, *shared_gate_w;
    uhg_gpu_expert_t *experts;
    uhg_gpu_expert_t  shared_exp;
} uhg_gpu_layer_t;

typedef struct {
    int              max_seq;
    uint32_t         n_layers, d_model, ffn_dim, vocab_size;
    uint32_t         n_heads, n_kv_heads, head_dim, rot_dim;
    uint32_t         rope_style, act_kind, norm_add_one, tie_word_embeddings;
    uint32_t         n_experts, moe_top_k, moe_ffn_dim, norm_topk_prob;
    uint32_t         has_shared_expert, shared_ffn_dim, has_gemma2_4norms;
    float            rms_eps, embed_scale, routed_scaling_factor;
    float            attn_softcap, final_softcap, attn_scale;
    const float     *inv_freq, *final_norm, *lm_head_bias;
    uhg_gpu_mat_t    embed_tokens, lm_head;
    uhg_gpu_layer_t *layers;
} uhg_gpu_model_t;

typedef void *(*hg_cuda_uhg_init_fn)(const uhg_gpu_model_t *desc);
typedef int   (*hg_cuda_uhg_forward_fn)(void *ctx, const int *h_ids, int T, int base_pos, float *h_out_logits, int *h_out_argmax);
typedef void  (*hg_cuda_uhg_free_fn)(void *ctx);

static int g_hg_cuda_hook_state = 0; /* 0 = uninitialized, 1 = active, -1 = disabled/absent */
static hg_cuda_try_matmul_fn     g_fn_hg_cuda_matmul     = NULL;
static hg_cuda_try_matmul_f32_fn g_fn_hg_cuda_matmul_f32 = NULL;
static hg_cuda_try_moe_pairs_fn  g_fn_hg_cuda_moe        = NULL;
static hg_cuda_prepin_blob_fn    g_fn_hg_cuda_prepin     = NULL;
static hg_cuda_uhg_init_fn       g_fn_hg_cuda_uhg_init   = NULL;
static hg_cuda_uhg_forward_fn    g_fn_hg_cuda_uhg_fwd    = NULL;
static hg_cuda_uhg_free_fn       g_fn_hg_cuda_uhg_free   = NULL;

static void hg_cuda_hook_init_once(void) {
    if (g_hg_cuda_hook_state != 0) return;
    const char *env = getenv("CLOVER_CUDA_GPUS");
    if (env && (strcmp(env, "none") == 0 || strcmp(env, "off") == 0 || strcmp(env, "cpu") == 0)) {
        g_hg_cuda_hook_state = -1;
        return;
    }
#ifdef _WIN32
    HMODULE h = LoadLibraryA("hg_cuda_accel.dll");
    if (h) {
        g_fn_hg_cuda_matmul     = (hg_cuda_try_matmul_fn)GetProcAddress(h, "hg_cuda_try_matmul");
        g_fn_hg_cuda_matmul_f32 = (hg_cuda_try_matmul_f32_fn)GetProcAddress(h, "hg_cuda_try_matmul_f32");
        g_fn_hg_cuda_moe        = (hg_cuda_try_moe_pairs_fn)GetProcAddress(h, "hg_cuda_try_moe_pairs");
        g_fn_hg_cuda_prepin     = (hg_cuda_prepin_blob_fn)GetProcAddress(h, "hg_cuda_prepin_blob");
        g_fn_hg_cuda_uhg_init   = (hg_cuda_uhg_init_fn)GetProcAddress(h, "hg_cuda_uhg_init");
        g_fn_hg_cuda_uhg_fwd    = (hg_cuda_uhg_forward_fn)GetProcAddress(h, "hg_cuda_uhg_forward");
        g_fn_hg_cuda_uhg_free   = (hg_cuda_uhg_free_fn)GetProcAddress(h, "hg_cuda_uhg_free");
    }
#else
    void *h = NULL;
    const char *lib_dir = getenv("CLOVER_NATIVE_LIB_DIR");
    if (lib_dir && lib_dir[0]) {
        char path_buf[1024];
        snprintf(path_buf, sizeof(path_buf), "%s/libhg_cuda_accel.so", lib_dir);
        h = dlopen(path_buf, RTLD_LAZY | RTLD_LOCAL);
    }
    if (!h) {
        Dl_info info;
        if (dladdr((const void *)&hg_cuda_hook_init_once, &info) && info.dli_fname) {
            const char *slash = strrchr(info.dli_fname, '/');
            if (slash) {
                char path_buf[1024];
                size_t dlen = (size_t)(slash - info.dli_fname);
                if (dlen < sizeof(path_buf) - 32) {
                    memcpy(path_buf, info.dli_fname, dlen);
                    snprintf(path_buf + dlen, sizeof(path_buf) - dlen, "/libhg_cuda_accel.so");
                    h = dlopen(path_buf, RTLD_LAZY | RTLD_LOCAL);
                }
            }
        }
    }
    if (!h) h = dlopen("libhg_cuda_accel.so", RTLD_LAZY | RTLD_LOCAL);
    if (!h) h = dlopen("/usr/local/lib/libhg_cuda_accel.so", RTLD_LAZY | RTLD_LOCAL);
    if (h) {
        g_fn_hg_cuda_matmul     = (hg_cuda_try_matmul_fn)dlsym(h, "hg_cuda_try_matmul");
        g_fn_hg_cuda_matmul_f32 = (hg_cuda_try_matmul_f32_fn)dlsym(h, "hg_cuda_try_matmul_f32");
        g_fn_hg_cuda_moe        = (hg_cuda_try_moe_pairs_fn)dlsym(h, "hg_cuda_try_moe_pairs");
        g_fn_hg_cuda_prepin     = (hg_cuda_prepin_blob_fn)dlsym(h, "hg_cuda_prepin_blob");
        g_fn_hg_cuda_uhg_init   = (hg_cuda_uhg_init_fn)dlsym(h, "hg_cuda_uhg_init");
        g_fn_hg_cuda_uhg_fwd    = (hg_cuda_uhg_forward_fn)dlsym(h, "hg_cuda_uhg_forward");
        g_fn_hg_cuda_uhg_free   = (hg_cuda_uhg_free_fn)dlsym(h, "hg_cuda_uhg_free");
    }
#endif
    g_hg_cuda_hook_state = (g_fn_hg_cuda_matmul && g_fn_hg_cuda_moe) ? 1 : -1;
}

static inline int hg_cuda_dispatch_matmul_f32(
    const uint8_t *h_tiles, const uint16_t *h_scales, const float *h_pre_diag,
    uint32_t R, uint32_t K, uint32_t bits,
    const float *h_X, float *h_Y, int T, int act_mode, int *out_argmax
) {
    if (g_hg_cuda_hook_state == 0) hg_cuda_hook_init_once();
    if (g_hg_cuda_hook_state != 1 || !g_fn_hg_cuda_matmul_f32) return 0;
    return g_fn_hg_cuda_matmul_f32(h_tiles, h_scales, h_pre_diag, R, K, bits, h_X, h_Y, T, act_mode, out_argmax);
}

static inline void *hg_cuda_dispatch_uhg_init(const uhg_gpu_model_t *desc) {
    if (g_hg_cuda_hook_state == 0) hg_cuda_hook_init_once();
    if (g_hg_cuda_hook_state != 1 || !g_fn_hg_cuda_uhg_init || !g_fn_hg_cuda_uhg_fwd) return NULL;
    return g_fn_hg_cuda_uhg_init(desc);
}

static inline int hg_cuda_dispatch_uhg_forward(void *ctx, const int *h_ids, int T, int base_pos, float *h_out_logits, int *h_out_argmax) {
    if (g_hg_cuda_hook_state != 1 || !g_fn_hg_cuda_uhg_fwd || !ctx) return 0;
    return g_fn_hg_cuda_uhg_fwd(ctx, h_ids, T, base_pos, h_out_logits, h_out_argmax);
}

static inline void hg_cuda_dispatch_uhg_free(void *ctx) {
    if (g_hg_cuda_hook_state == 1 && g_fn_hg_cuda_uhg_free && ctx) g_fn_hg_cuda_uhg_free(ctx);
}

static inline int hg_cuda_dispatch_prepin(const uint8_t *h_base, size_t total_b) {
    if (g_hg_cuda_hook_state == 0) hg_cuda_hook_init_once();
    if (g_hg_cuda_hook_state != 1 || !g_fn_hg_cuda_prepin || !h_base || total_b == 0) return 0;
    return g_fn_hg_cuda_prepin(h_base, total_b);
}

static inline int hg_cuda_dispatch_matmul(
    const uint8_t *h_tiles, const uint16_t *h_scales,
    uint32_t R, uint32_t K, uint32_t bits,
    const int8_t *h_xq, const float *h_xsc,
    float *h_Y, int T, int act_mode
) {
    if (g_hg_cuda_hook_state == 0) hg_cuda_hook_init_once();
    if (g_hg_cuda_hook_state != 1) return 0;
    return g_fn_hg_cuda_matmul(h_tiles, h_scales, R, K, bits, h_xq, h_xsc, h_Y, T, act_mode);
}

static inline int hg_cuda_dispatch_moe_pairs(
    const uint8_t *h_exp_base, uint32_t n_exp_total, size_t exp_stride,
    size_t up_tiles_off, size_t dn_blob_off,
    uint32_t R_up, uint32_t K_up, uint32_t R_dn, uint32_t K_dn,
    uint32_t bits, int act_mode, int bf16_dn_round,
    const int8_t *h_xq, const float *h_xsc, int T,
    const int *h_pair_tok, const int *h_pair_slot, const float *h_pair_w, int n_pairs,
    float *h_out_add
) {
    if (g_hg_cuda_hook_state == 0) hg_cuda_hook_init_once();
    if (g_hg_cuda_hook_state != 1) return 0;
    return g_fn_hg_cuda_moe(
        h_exp_base, n_exp_total, exp_stride, up_tiles_off, dn_blob_off,
        R_up, K_up, R_dn, K_dn, bits, act_mode, bf16_dn_round,
        h_xq, h_xsc, T, h_pair_tok, h_pair_slot, h_pair_w, n_pairs, h_out_add
    );
}

#endif /* CLOVER_HG_CUDA_HOOK_H */
