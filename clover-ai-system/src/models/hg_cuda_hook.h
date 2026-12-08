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
typedef int   (*hg_cuda_uhg_step_slotted_fn)(
    void *ctx,
    const int *h_ids, const int *h_slots, const int *h_pos, int T, int slot_stride,
    const int *h_out_rows, int n_out, int *h_out_argmax, float *h_out_logits
);
typedef void  (*hg_cuda_uhg_free_fn)(void *ctx);

/*
 * Model-Independent `HG` Engine Operator Descriptor (`hg_model_desc_t` / `hg_engine_gpu_*`):
 *   Zero hardcoded model names or dimensions — every Transformer, Gated-DeltaNet (`GDN`),
 *   State-Space (`Mamba-2`), Latent-Attention (`MLA`), Dense-FFN, and Sparse/Latent MoE layer
 *   is described purely by runtime numerical dimensions and operator enums!
 */
enum {
    HG_SEQ_NONE   = 0,
    HG_SEQ_GQA    = 1, /* Standard, Softcapped, NoPE, or Output-Gated GQA / MHA / MQA */
    HG_SEQ_GDN    = 2, /* Linear Gated-DeltaNet (`conv1d` + `[H_v, dk, dv]` delta recurrence) */
    HG_SEQ_MAMBA2 = 3  /* State-Space Mamba-2 (`conv1d` + `[H_ssm, d_head, d_state]` scan) */
};

enum {
    HG_FFN_NONE  = 0,
    HG_FFN_DENSE = 1,
    HG_FFN_MOE   = 2
};

typedef struct {
    uint32_t       R, K, bits;
    const float    *pre_diag;
    const uint16_t *scales_fp16;
    const uint8_t  *tiles;
} hg_mat_desc_t;

typedef struct {
    uint32_t       seq_kind; /* HG_SEQ_* */
    uint32_t       ffn_kind; /* HG_FFN_* */
    const float   *in_ln, *post_ln;

    /* HG_SEQ_GQA parameters */
    uint32_t       n_heads, n_kv_heads, head_dim, rot_dim;
    int            has_attn_gate; /* 1 if q_proj emits `[qh(hd), gh(hd)]` per head */
    float          attn_scale;
    const float   *qn, *kn;
    hg_mat_desc_t  q, k, v, o;

    /* HG_SEQ_GDN / HG_SEQ_MAMBA2 parameters */
    uint32_t       conv_channels, conv_taps;
    uint32_t       n_v_heads, n_k_heads, ssm_d_state, ssm_n_groups, norm_groups;
    uint32_t       qkv_dim, z_dim, inner_dim;
    const float   *conv_w, *conv_b, *a_w, *b_w, *neg_exp_A, *dt_bias, *D_skip, *sub_norm;
    hg_mat_desc_t  qkv, z, dt_proj, seq_out;

    /* HG_FFN_DENSE / HG_FFN_MOE parameters */
    uint32_t       n_experts_routed, n_experts_stored, top_k;
    uint32_t       moe_in_dim, moe_ffn_dim, shared_ffn_dim;
    uint32_t       exp_stride, up_tiles_off, dn_blob_off;
    int            router_mode;   /* 0 = softmax, 1 = sigmoid + correction bias */
    int            up_act_mode;   /* 1 = SwiGLU, 3 = BF16 ReLU^2 */
    int            sh_act_mode;   /* 1 = SwiGLU, 3 = BF16 ReLU^2 */
    int            bf16_round;    /* 1 = BF16-rounded activations/residuals */
    int            has_latent_proj;
    float          routed_scale;
    const float   *gate_w, *gate_b, *sh_g, *pre_diag_up;
    const uint8_t *exp_base;
    hg_mat_desc_t  fc1, fc2, sh_up, sh_dn;

    /* Optional Multi-Stream Gated Hyper-Connections (`hc_count > 1`, e.g. `4` streams x `D`) */
    const float   *attn_hc_norm, *attn_hc_inj;
    hg_mat_desc_t  attn_hc_dn, attn_hc_up;
    const float   *mlp_hc_norm, *mlp_hc_inj;
    hg_mat_desc_t  mlp_hc_dn, mlp_hc_up;

    /* Optional `GDN` output gate mode (`0` = SiLU, `1` = Sigmoid) */
    int            gdn_gate_sigmoid;

    /* Optional Per-Layer N-Gram Embedding (`PLE`) injection (`has_ple == 1`, `0 B` GPU table VRAM via host mmap) */
    int            has_ple;
    uint32_t       ple_conv_dilation; /* e.g. 3 -> short_conv_state_len = 9 */
    const float   *ple_norm_key, *ple_norm_query, *ple_norm_conv, *ple_conv_w;
    hg_mat_desc_t  ple_key_proj, ple_val_proj;

    /* Optional Sparse Block-Compressed Attention Indexer (`QSA`, `has_qsa_indexer == 1`, up to 1M context) */
    int            has_qsa_indexer;
    uint32_t       qsa_n_heads, qsa_head_dim, qsa_budget, qsa_compress_ratio;
    const float   *qsa_qn, *qsa_kn;
    hg_mat_desc_t  qsa_qk_proj;
} hg_layer_desc_t;

typedef void (*hg_ple_lookup_fn)(
    void *user_ctx, const int *h_ids, const int *h_slots, const int *h_pos, int T, float *out_ple_emb
);

typedef struct {
    int              n_layers, max_seq, max_slots;
    uint32_t         d_model, vocab_size;
    float            rms_eps;
    int              bf16_round;
    const uint8_t   *lut16_u8;
    const float     *norm_w, *inv_freq;
    uint32_t         inv_freq_len;
    hg_mat_desc_t    emb_mat, lm_mat;
    hg_layer_desc_t *layers;

    /* Optional Multi-Stream Hyper-Connection final mixer & host-mmap PLE lookup callback */
    uint32_t         hc_count, hc_lowrank;
    const float     *final_hc_norm;
    hg_mat_desc_t    final_hc_dn, final_hc_up;
    hg_ple_lookup_fn ple_lookup_cb;
    void            *ple_user_ctx;
} hg_model_desc_t;

/* Optional 1-Layer Multi-Token Prediction (`MTP`) Descriptor (`residual_linear_shared` + QSA/MoE + HC mixer) */
typedef struct {
    const float    *pre_fc_norm_emb; /* [d_model] */
    const float    *pre_fc_norm_hid; /* [hc_count * d_model] */
    hg_mat_desc_t   fc_emb;          /* [d_model, d_model] */
    hg_mat_desc_t   fc_hid;          /* [d_model, d_model] */
    hg_layer_desc_t layer;           /* 1 QSA + MoE layer */
    const float    *final_hc_norm;   /* [hc_count * d_model] */
    hg_mat_desc_t   final_hc_dn;
    hg_mat_desc_t   final_hc_up;
} hg_mtp_desc_t;

typedef void *(*hg_engine_gpu_init_fn)(const hg_model_desc_t *desc);
typedef void  (*hg_engine_gpu_reset_fn)(void *ctx);
typedef int   (*hg_engine_gpu_save_prefix_fn)(void *ctx, int prefix_len);
typedef int   (*hg_engine_gpu_restore_prefix_fn)(void *ctx, int prefix_len);
typedef int   (*hg_engine_gpu_save_session_fn)(void *ctx, int session_len);
typedef int   (*hg_engine_gpu_restore_session_fn)(void *ctx, int session_len);
typedef int   (*hg_engine_gpu_step_slotted_fn)(
    void *ctx,
    const int *h_ids, const int *h_slots, const int *h_pos, int T, int slot_stride,
    const int *h_out_rows, int n_out, int *h_out_argmax, float *h_out_hidden, float *h_out_logits
);
typedef int   (*hg_engine_gpu_set_sample_params_fn)(
    void *ctx, float temperature, float top_p, uint64_t seed
);
typedef int   (*hg_engine_gpu_set_soft_inputs_fn)(
    void *ctx, const float *h_soft, int n_soft
);
typedef int   (*hg_engine_gpu_set_mrope_pos3_fn)(
    void *ctx, const int *h_pos3, int n_tokens, int slot0_rope_delta
);
typedef int   (*hg_engine_gpu_get_last_hidden_fn)(
    void *ctx, float *h_out_hidden
);
typedef int   (*hg_engine_gpu_reload_conscience_lora_fn)(
    void *ctx, const char *clv_bin, float *out_scale
);
typedef int   (*hg_engine_gpu_init_mtp_fn)(
    void *ctx, const hg_mtp_desc_t *mtp_desc, size_t min_free_vram_bytes
);
typedef int   (*hg_engine_gpu_step_mtp_verify_fn)(
    void *ctx, int cur_tok, int base_pos, int slot_stride,
    float temperature, float top_p, uint64_t seed,
    int *out_tok0, int *out_tok1, int *out_n_accepted
);
typedef int   (*hg_engine_gpu_rollback_mtp_bonus_fn)(void *ctx);
typedef void  (*hg_engine_gpu_free_fn)(void *ctx);
typedef int   (*hg_cuda_prepin_striped_fn)(const uint8_t *h_base, uint32_t n_exp_total, size_t exp_stride);
typedef int   (*hg_cuda_try_router_topk_fn)(
    const float *h_gate_w, const float *h_gate_b,
    int D, int E_cnt, int top_k, int router_mode, float routed_scale,
    const float *h_x, int T, int *out_sel_idx, float *out_sel_w
);
typedef int   (*hg_cuda_try_kda_step_fn)(
    const void *layer_key, int max_slots, int H_heads, int hd,
    const float *h_qc, const float *h_kc, const float *h_vc,
    const float *h_dtb, const float *h_A_neg, const float *h_o_norm,
    const float *h_q_raw, const float *h_k_raw, const float *h_v_raw,
    const float *h_b_raw, const float *h_fb_o, const float *h_g_raw,
    const int *h_slots, const int *h_pos, int save_rollback, int T,
    float *out_a_out
);
typedef void  (*hg_cuda_kda_reset_all_fn)(void);
typedef void  (*hg_cuda_kda_reset_slot_fn)(int slot);
typedef int   (*hg_cuda_kda_rollback_fn)(const void *layer_key, int base_pos, int keep_n);

static int g_hg_cuda_hook_state = 0; /* 0 = uninitialized, 1 = active, -1 = disabled/absent */
static hg_cuda_try_matmul_fn          g_fn_hg_cuda_matmul      = NULL;
static hg_cuda_try_matmul_f32_fn      g_fn_hg_cuda_matmul_f32  = NULL;
static hg_cuda_try_moe_pairs_fn       g_fn_hg_cuda_moe         = NULL;
static hg_cuda_prepin_blob_fn         g_fn_hg_cuda_prepin      = NULL;
static hg_cuda_prepin_striped_fn      g_fn_hg_prepin_striped   = NULL;
static hg_cuda_try_router_topk_fn     g_fn_hg_router_topk      = NULL;
static hg_cuda_try_kda_step_fn        g_fn_hg_kda_step         = NULL;
static hg_cuda_kda_reset_all_fn       g_fn_hg_kda_reset        = NULL;
static hg_cuda_kda_reset_slot_fn      g_fn_hg_kda_reset_slot   = NULL;
static hg_cuda_kda_rollback_fn        g_fn_hg_kda_rollback     = NULL;
static hg_cuda_uhg_init_fn            g_fn_hg_cuda_uhg_init    = NULL;
static hg_cuda_uhg_forward_fn         g_fn_hg_cuda_uhg_fwd     = NULL;
static hg_cuda_uhg_step_slotted_fn    g_fn_hg_cuda_uhg_slotted = NULL;
static hg_cuda_uhg_free_fn            g_fn_hg_cuda_uhg_free    = NULL;
static hg_engine_gpu_init_fn          g_fn_hg_engine_init      = NULL;
static hg_engine_gpu_reset_fn         g_fn_hg_engine_reset     = NULL;
static hg_engine_gpu_save_prefix_fn   g_fn_hg_engine_save_pfx  = NULL;
static hg_engine_gpu_restore_prefix_fn g_fn_hg_engine_rest_pfx = NULL;
static hg_engine_gpu_save_session_fn  g_fn_hg_engine_save_sess = NULL;
static hg_engine_gpu_restore_session_fn g_fn_hg_engine_rest_sess = NULL;
static hg_engine_gpu_step_slotted_fn  g_fn_hg_engine_slotted   = NULL;
static hg_engine_gpu_set_sample_params_fn g_fn_hg_engine_set_sample = NULL;
static hg_engine_gpu_set_soft_inputs_fn g_fn_hg_engine_set_soft = NULL;
static hg_engine_gpu_set_mrope_pos3_fn g_fn_hg_engine_set_mrope = NULL;
static hg_engine_gpu_get_last_hidden_fn g_fn_hg_engine_get_l39 = NULL;
static hg_engine_gpu_reload_conscience_lora_fn g_fn_hg_engine_reload_lora = NULL;
static hg_engine_gpu_init_mtp_fn      g_fn_hg_engine_init_mtp  = NULL;
static hg_engine_gpu_step_mtp_verify_fn g_fn_hg_engine_mtp_ver = NULL;
static hg_engine_gpu_rollback_mtp_bonus_fn g_fn_hg_engine_mtp_rb = NULL;
static hg_engine_gpu_free_fn          g_fn_hg_engine_free      = NULL;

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
        g_fn_hg_cuda_matmul      = (hg_cuda_try_matmul_fn)GetProcAddress(h, "hg_cuda_try_matmul");
        g_fn_hg_cuda_matmul_f32  = (hg_cuda_try_matmul_f32_fn)GetProcAddress(h, "hg_cuda_try_matmul_f32");
        g_fn_hg_cuda_moe         = (hg_cuda_try_moe_pairs_fn)GetProcAddress(h, "hg_cuda_try_moe_pairs");
        g_fn_hg_cuda_prepin      = (hg_cuda_prepin_blob_fn)GetProcAddress(h, "hg_cuda_prepin_blob");
        g_fn_hg_prepin_striped   = (hg_cuda_prepin_striped_fn)GetProcAddress(h, "hg_cuda_prepin_striped");
        g_fn_hg_router_topk      = (hg_cuda_try_router_topk_fn)GetProcAddress(h, "hg_cuda_try_router_topk");
        g_fn_hg_kda_step         = (hg_cuda_try_kda_step_fn)GetProcAddress(h, "hg_cuda_try_kda_step_slotted");
        g_fn_hg_kda_reset        = (hg_cuda_kda_reset_all_fn)GetProcAddress(h, "hg_cuda_kda_reset_all");
        g_fn_hg_kda_reset_slot   = (hg_cuda_kda_reset_slot_fn)GetProcAddress(h, "hg_cuda_kda_reset_slot");
        g_fn_hg_kda_rollback     = (hg_cuda_kda_rollback_fn)GetProcAddress(h, "hg_cuda_kda_rollback");
        g_fn_hg_cuda_uhg_init    = (hg_cuda_uhg_init_fn)GetProcAddress(h, "hg_cuda_uhg_init");
        g_fn_hg_cuda_uhg_fwd     = (hg_cuda_uhg_forward_fn)GetProcAddress(h, "hg_cuda_uhg_forward");
        g_fn_hg_cuda_uhg_slotted = (hg_cuda_uhg_step_slotted_fn)GetProcAddress(h, "hg_cuda_uhg_step_slotted");
        g_fn_hg_cuda_uhg_free    = (hg_cuda_uhg_free_fn)GetProcAddress(h, "hg_cuda_uhg_free");
        g_fn_hg_engine_init      = (hg_engine_gpu_init_fn)GetProcAddress(h, "hg_engine_gpu_init");
        g_fn_hg_engine_reset     = (hg_engine_gpu_reset_fn)GetProcAddress(h, "hg_engine_gpu_reset");
        g_fn_hg_engine_save_pfx  = (hg_engine_gpu_save_prefix_fn)GetProcAddress(h, "hg_engine_gpu_save_prefix");
        g_fn_hg_engine_rest_pfx  = (hg_engine_gpu_restore_prefix_fn)GetProcAddress(h, "hg_engine_gpu_restore_prefix");
        g_fn_hg_engine_save_sess = (hg_engine_gpu_save_session_fn)GetProcAddress(h, "hg_engine_gpu_save_session");
        g_fn_hg_engine_rest_sess = (hg_engine_gpu_restore_session_fn)GetProcAddress(h, "hg_engine_gpu_restore_session");
        g_fn_hg_engine_slotted   = (hg_engine_gpu_step_slotted_fn)GetProcAddress(h, "hg_engine_gpu_step_slotted");
        g_fn_hg_engine_set_sample = (hg_engine_gpu_set_sample_params_fn)GetProcAddress(h, "hg_engine_gpu_set_sample_params");
        g_fn_hg_engine_set_soft  = (hg_engine_gpu_set_soft_inputs_fn)GetProcAddress(h, "hg_engine_gpu_set_soft_inputs");
        g_fn_hg_engine_set_mrope = (hg_engine_gpu_set_mrope_pos3_fn)GetProcAddress(h, "hg_engine_gpu_set_mrope_pos3");
        g_fn_hg_engine_get_l39   = (hg_engine_gpu_get_last_hidden_fn)GetProcAddress(h, "hg_engine_gpu_get_last_hidden");
        g_fn_hg_engine_reload_lora = (hg_engine_gpu_reload_conscience_lora_fn)GetProcAddress(h, "hg_engine_gpu_reload_conscience_lora");
        g_fn_hg_engine_init_mtp  = (hg_engine_gpu_init_mtp_fn)GetProcAddress(h, "hg_engine_gpu_init_mtp");
        g_fn_hg_engine_mtp_ver   = (hg_engine_gpu_step_mtp_verify_fn)GetProcAddress(h, "hg_engine_gpu_step_mtp_verify");
        g_fn_hg_engine_mtp_rb    = (hg_engine_gpu_rollback_mtp_bonus_fn)GetProcAddress(h, "hg_engine_gpu_rollback_mtp_bonus");
        g_fn_hg_engine_free      = (hg_engine_gpu_free_fn)GetProcAddress(h, "hg_engine_gpu_free");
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
        g_fn_hg_cuda_matmul      = (hg_cuda_try_matmul_fn)dlsym(h, "hg_cuda_try_matmul");
        g_fn_hg_cuda_matmul_f32  = (hg_cuda_try_matmul_f32_fn)dlsym(h, "hg_cuda_try_matmul_f32");
        g_fn_hg_cuda_moe         = (hg_cuda_try_moe_pairs_fn)dlsym(h, "hg_cuda_try_moe_pairs");
        g_fn_hg_cuda_prepin      = (hg_cuda_prepin_blob_fn)dlsym(h, "hg_cuda_prepin_blob");
        g_fn_hg_prepin_striped   = (hg_cuda_prepin_striped_fn)dlsym(h, "hg_cuda_prepin_striped");
        g_fn_hg_router_topk      = (hg_cuda_try_router_topk_fn)dlsym(h, "hg_cuda_try_router_topk");
        g_fn_hg_kda_step         = (hg_cuda_try_kda_step_fn)dlsym(h, "hg_cuda_try_kda_step_slotted");
        g_fn_hg_kda_reset        = (hg_cuda_kda_reset_all_fn)dlsym(h, "hg_cuda_kda_reset_all");
        g_fn_hg_kda_reset_slot   = (hg_cuda_kda_reset_slot_fn)dlsym(h, "hg_cuda_kda_reset_slot");
        g_fn_hg_kda_rollback     = (hg_cuda_kda_rollback_fn)dlsym(h, "hg_cuda_kda_rollback");
        g_fn_hg_cuda_uhg_init    = (hg_cuda_uhg_init_fn)dlsym(h, "hg_cuda_uhg_init");
        g_fn_hg_cuda_uhg_fwd     = (hg_cuda_uhg_forward_fn)dlsym(h, "hg_cuda_uhg_forward");
        g_fn_hg_cuda_uhg_slotted = (hg_cuda_uhg_step_slotted_fn)dlsym(h, "hg_cuda_uhg_step_slotted");
        g_fn_hg_cuda_uhg_free    = (hg_cuda_uhg_free_fn)dlsym(h, "hg_cuda_uhg_free");
        g_fn_hg_engine_init      = (hg_engine_gpu_init_fn)dlsym(h, "hg_engine_gpu_init");
        g_fn_hg_engine_reset     = (hg_engine_gpu_reset_fn)dlsym(h, "hg_engine_gpu_reset");
        g_fn_hg_engine_save_pfx  = (hg_engine_gpu_save_prefix_fn)dlsym(h, "hg_engine_gpu_save_prefix");
        g_fn_hg_engine_rest_pfx  = (hg_engine_gpu_restore_prefix_fn)dlsym(h, "hg_engine_gpu_restore_prefix");
        g_fn_hg_engine_save_sess = (hg_engine_gpu_save_session_fn)dlsym(h, "hg_engine_gpu_save_session");
        g_fn_hg_engine_rest_sess = (hg_engine_gpu_restore_session_fn)dlsym(h, "hg_engine_gpu_restore_session");
        g_fn_hg_engine_slotted   = (hg_engine_gpu_step_slotted_fn)dlsym(h, "hg_engine_gpu_step_slotted");
        g_fn_hg_engine_set_sample = (hg_engine_gpu_set_sample_params_fn)dlsym(h, "hg_engine_gpu_set_sample_params");
        g_fn_hg_engine_set_soft  = (hg_engine_gpu_set_soft_inputs_fn)dlsym(h, "hg_engine_gpu_set_soft_inputs");
        g_fn_hg_engine_set_mrope = (hg_engine_gpu_set_mrope_pos3_fn)dlsym(h, "hg_engine_gpu_set_mrope_pos3");
        g_fn_hg_engine_get_l39   = (hg_engine_gpu_get_last_hidden_fn)dlsym(h, "hg_engine_gpu_get_last_hidden");
        g_fn_hg_engine_reload_lora = (hg_engine_gpu_reload_conscience_lora_fn)dlsym(h, "hg_engine_gpu_reload_conscience_lora");
        g_fn_hg_engine_init_mtp  = (hg_engine_gpu_init_mtp_fn)dlsym(h, "hg_engine_gpu_init_mtp");
        g_fn_hg_engine_mtp_ver   = (hg_engine_gpu_step_mtp_verify_fn)dlsym(h, "hg_engine_gpu_step_mtp_verify");
        g_fn_hg_engine_mtp_rb    = (hg_engine_gpu_rollback_mtp_bonus_fn)dlsym(h, "hg_engine_gpu_rollback_mtp_bonus");
        g_fn_hg_engine_free      = (hg_engine_gpu_free_fn)dlsym(h, "hg_engine_gpu_free");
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

static inline int hg_cuda_dispatch_uhg_step_slotted(
    void *ctx,
    const int *h_ids, const int *h_slots, const int *h_pos, int T, int slot_stride,
    const int *h_out_rows, int n_out, int *h_out_argmax, float *h_out_logits
) {
    if (g_hg_cuda_hook_state != 1 || !g_fn_hg_cuda_uhg_slotted || !ctx) return 0;
    return g_fn_hg_cuda_uhg_slotted(ctx, h_ids, h_slots, h_pos, T, slot_stride, h_out_rows, n_out, h_out_argmax, h_out_logits);
}

static inline void hg_cuda_dispatch_uhg_free(void *ctx) {
    if (g_hg_cuda_hook_state == 1 && g_fn_hg_cuda_uhg_free && ctx) g_fn_hg_cuda_uhg_free(ctx);
}

static inline void *hg_cuda_dispatch_engine_init(const hg_model_desc_t *desc) {
    if (g_hg_cuda_hook_state == 0) hg_cuda_hook_init_once();
    if (g_hg_cuda_hook_state != 1 || !g_fn_hg_engine_init || !g_fn_hg_engine_slotted) return NULL;
    return g_fn_hg_engine_init(desc);
}

static inline void hg_cuda_dispatch_engine_reset(void *ctx) {
    if (g_hg_cuda_hook_state == 1 && g_fn_hg_engine_reset && ctx) g_fn_hg_engine_reset(ctx);
}

static inline int hg_cuda_dispatch_engine_save_prefix(void *ctx, int prefix_len) {
    if (g_hg_cuda_hook_state == 1 && g_fn_hg_engine_save_pfx && ctx && prefix_len > 0) {
        return g_fn_hg_engine_save_pfx(ctx, prefix_len);
    }
    return 0;
}

static inline int hg_cuda_dispatch_engine_restore_prefix(void *ctx, int prefix_len) {
    if (g_hg_cuda_hook_state == 1 && g_fn_hg_engine_rest_pfx && ctx && prefix_len > 0) {
        return g_fn_hg_engine_rest_pfx(ctx, prefix_len);
    }
    return 0;
}

static inline int hg_cuda_dispatch_engine_save_session(void *ctx, int session_len) {
    if (g_hg_cuda_hook_state == 1 && g_fn_hg_engine_save_sess && ctx && session_len > 0) {
        return g_fn_hg_engine_save_sess(ctx, session_len);
    }
    return 0;
}

static inline int hg_cuda_dispatch_engine_restore_session(void *ctx, int session_len) {
    if (g_hg_cuda_hook_state == 1 && g_fn_hg_engine_rest_sess && ctx && session_len > 0) {
        return g_fn_hg_engine_rest_sess(ctx, session_len);
    }
    return 0;
}

static inline int hg_cuda_dispatch_engine_step_slotted(
    void *ctx,
    const int *h_ids, const int *h_slots, const int *h_pos, int T, int slot_stride,
    const int *h_out_rows, int n_out, int *h_out_argmax, float *h_out_hidden, float *h_out_logits
) {
    if (g_hg_cuda_hook_state != 1 || !g_fn_hg_engine_slotted || !ctx) return 0;
    return g_fn_hg_engine_slotted(ctx, h_ids, h_slots, h_pos, T, slot_stride, h_out_rows, n_out, h_out_argmax, h_out_hidden, h_out_logits);
}

static inline int hg_cuda_dispatch_engine_set_sample_params(
    void *ctx, float temperature, float top_p, uint64_t seed
) {
    if (g_hg_cuda_hook_state != 1 || !g_fn_hg_engine_set_sample || !ctx) return 0;
    return g_fn_hg_engine_set_sample(ctx, temperature, top_p, seed);
}

static inline int hg_cuda_dispatch_engine_set_soft_inputs(
    void *ctx, const float *h_soft, int n_soft
) {
    if (g_hg_cuda_hook_state != 1 || !g_fn_hg_engine_set_soft || !ctx) return 0;
    return g_fn_hg_engine_set_soft(ctx, h_soft, n_soft);
}

static inline int hg_cuda_dispatch_engine_set_mrope_pos3(
    void *ctx, const int *h_pos3, int n_tokens, int slot0_rope_delta
) {
    if (g_hg_cuda_hook_state != 1 || !g_fn_hg_engine_set_mrope || !ctx) return 0;
    return g_fn_hg_engine_set_mrope(ctx, h_pos3, n_tokens, slot0_rope_delta);
}

static inline int hg_cuda_dispatch_engine_get_last_hidden(
    void *ctx, float *h_out_hidden
) {
    if (g_hg_cuda_hook_state != 1 || !g_fn_hg_engine_get_l39 || !ctx || !h_out_hidden) return 0;
    return g_fn_hg_engine_get_l39(ctx, h_out_hidden);
}

static inline int hg_cuda_dispatch_engine_reload_conscience_lora(
    void *ctx, const char *clv_bin, float *out_scale
) {
    if (g_hg_cuda_hook_state != 1 || !g_fn_hg_engine_reload_lora || !ctx || !clv_bin) return 0;
    return g_fn_hg_engine_reload_lora(ctx, clv_bin, out_scale);
}

static inline int hg_cuda_dispatch_engine_init_mtp(
    void *ctx, const hg_mtp_desc_t *mtp_desc, size_t min_free_vram_bytes
) {
    if (g_hg_cuda_hook_state != 1 || !g_fn_hg_engine_init_mtp || !ctx || !mtp_desc) return 0;
    return g_fn_hg_engine_init_mtp(ctx, mtp_desc, min_free_vram_bytes);
}

static inline int hg_cuda_dispatch_engine_step_mtp_verify(
    void *ctx, int cur_tok, int base_pos, int slot_stride,
    float temperature, float top_p, uint64_t seed,
    int *out_tok0, int *out_tok1, int *out_n_accepted
) {
    if (g_hg_cuda_hook_state != 1 || !g_fn_hg_engine_mtp_ver || !ctx) return 0;
    return g_fn_hg_engine_mtp_ver(
        ctx, cur_tok, base_pos, slot_stride, temperature, top_p, seed,
        out_tok0, out_tok1, out_n_accepted
    );
}

static inline int hg_cuda_dispatch_engine_rollback_mtp_bonus(void *ctx) {
    if (g_hg_cuda_hook_state != 1 || !g_fn_hg_engine_mtp_rb || !ctx) return 0;
    return g_fn_hg_engine_mtp_rb(ctx);
}

static inline void hg_cuda_dispatch_engine_free(void *ctx) {
    if (g_hg_cuda_hook_state == 1 && g_fn_hg_engine_free && ctx) g_fn_hg_engine_free(ctx);
}

static inline int hg_cuda_dispatch_prepin(const uint8_t *h_base, size_t total_b) {
    if (g_hg_cuda_hook_state == 0) hg_cuda_hook_init_once();
    if (g_hg_cuda_hook_state != 1 || !g_fn_hg_cuda_prepin || !h_base || total_b == 0) return 0;
    return g_fn_hg_cuda_prepin(h_base, total_b);
}

static inline int hg_cuda_dispatch_prepin_striped(const uint8_t *h_base, uint32_t n_exp_total, size_t exp_stride) {
    if (g_hg_cuda_hook_state == 0) hg_cuda_hook_init_once();
    if (g_hg_cuda_hook_state != 1 || !g_fn_hg_prepin_striped || !h_base || n_exp_total == 0 || exp_stride == 0) return 0;
    return g_fn_hg_prepin_striped(h_base, n_exp_total, exp_stride);
}

static inline int hg_cuda_dispatch_router_topk(
    const float *h_gate_w, const float *h_gate_b,
    int D, int E_cnt, int top_k, int router_mode, float routed_scale,
    const float *h_x, int T, int *out_sel_idx, float *out_sel_w
) {
    if (g_hg_cuda_hook_state == 0) hg_cuda_hook_init_once();
    if (g_hg_cuda_hook_state != 1 || !g_fn_hg_router_topk) return 0;
    return g_fn_hg_router_topk(h_gate_w, h_gate_b, D, E_cnt, top_k, router_mode, routed_scale, h_x, T, out_sel_idx, out_sel_w);
}

static inline int hg_cuda_dispatch_kda_step(
    const void *layer_key, int max_slots, int H_heads, int hd,
    const float *h_qc, const float *h_kc, const float *h_vc,
    const float *h_dtb, const float *h_A_neg, const float *h_o_norm,
    const float *h_q_raw, const float *h_k_raw, const float *h_v_raw,
    const float *h_b_raw, const float *h_fb_o, const float *h_g_raw,
    const int *h_slots, const int *h_pos, int save_rollback, int T,
    float *out_a_out
) {
    if (g_hg_cuda_hook_state == 0) hg_cuda_hook_init_once();
    if (g_hg_cuda_hook_state != 1 || !g_fn_hg_kda_step) return 0;
    return g_fn_hg_kda_step(
        layer_key, max_slots, H_heads, hd, h_qc, h_kc, h_vc, h_dtb, h_A_neg, h_o_norm,
        h_q_raw, h_k_raw, h_v_raw, h_b_raw, h_fb_o, h_g_raw,
        h_slots, h_pos, save_rollback, T, out_a_out
    );
}

static inline void hg_cuda_dispatch_kda_reset_all(void) {
    if (g_hg_cuda_hook_state == 1 && g_fn_hg_kda_reset) g_fn_hg_kda_reset();
}

static inline void hg_cuda_dispatch_kda_reset_slot(int slot) {
    if (g_hg_cuda_hook_state == 1 && g_fn_hg_kda_reset_slot) g_fn_hg_kda_reset_slot(slot);
}

static inline int hg_cuda_dispatch_kda_rollback(const void *layer_key, int base_pos, int keep_n) {
    if (g_hg_cuda_hook_state != 1 || !g_fn_hg_kda_rollback) return 0;
    return g_fn_hg_kda_rollback(layer_key, base_pos, keep_n);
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
