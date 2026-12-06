/*
 * cloverd.h — Zero-Python Native C11 + Inline PTX Brain Daemon Wire Protocol & Engine ABI
 * (`clover-ai-system/src/cloverd/cloverd.h`)
 *
 * Defines the `tsock://` binary `CLTS` v1 protocol (`4 B/tok` zero-JSON streaming + structured
 * hardware/throughput telemetry trailer) and dynamic `libqwen4_35b_hg4.so` / `libcloverd_ptx.so`
 * function pointer contracts.
 */
#ifndef CLOVERD_H
#define CLOVERD_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Default daemon ports */
#define CLOVERD_DEFAULT_TSOCK_PORT 8789
#define CLOVERD_DEFAULT_HTTP_PORT  8791

/* Binary `CLTS` wire protocol constants (Little-Endian) */
#define CLOVERD_MAGIC_STR          "CLTS"
#define CLOVERD_MAGIC_U32          0x53544C43u /* 'C' | ('L'<<8) | ('T'<<16) | ('S'<<24) */
#define CLOVERD_PROTO_VERSION      1u
#define CLOVERD_MAX_PAYLOAD_BYTES  (64u * 1024u * 1024u)
#define CLOVERD_VOCAB_QWEN4        248320
#define CLOVERD_EMBED_DIM_QWEN4    2048

/* Request / response opcodes */
enum cloverd_opcode_e {
    OP_PING           = 0x01,
    OP_PREFILL_GEN    = 0x02,
    OP_EMBED_SOFT     = 0x03,
    OP_BODY_TELEMETRY = 0x04,
    OP_STOP           = 0x05,
    OP_ERROR          = 0xFF
};

/* Frame header flags */
enum cloverd_frame_flags_e {
    CLOVERD_FLAG_NONE   = 0x0000u,
    CLOVERD_FLAG_STREAM = 0x0001u, /* Payload is followed by 4B int32 token stream + sentinel + trailer */
    CLOVERD_FLAG_MOCK   = 0x0002u, /* Served by deterministic built-in mock engine */
    CLOVERD_FLAG_ERROR  = 0x8000u  /* Payload contains UTF-8 error message */
};

/* Stream termination sentinels (< 0; all valid BPE/vocab token IDs are >= 0) */
enum cloverd_stream_sentinel_e {
    CLOVERD_STREAM_END     = -1,
    CLOVERD_STREAM_STOPPED = -2,
    CLOVERD_STREAM_ERROR   = -3
};

/* Telemetry trailer status flags */
enum cloverd_telemetry_flags_e {
    CLOVERD_TELEM_OK           = 0x00u,
    CLOVERD_TELEM_STOPPED      = 0x01u,
    CLOVERD_TELEM_GPU_RESIDENT = 0x02u,
    CLOVERD_TELEM_CUDA_PINNED  = 0x04u,
    CLOVERD_TELEM_MLOCKED_RING = 0x08u,
    CLOVERD_TELEM_MOCK_ENGINE  = 0x10u
};

/* 16-byte wire frame header (`<4sBBHII`) */
typedef struct {
    char     magic[4];    /* "CLTS" */
    uint8_t  version;     /* CLOVERD_PROTO_VERSION = 1 */
    uint8_t  opcode;      /* enum cloverd_opcode_e */
    uint16_t flags;       /* enum cloverd_frame_flags_e */
    uint32_t req_id;      /* Client-correlated request identifier */
    uint32_t payload_len; /* Byte length of fixed request/response body */
} cloverd_hdr_t;

/* 16-byte `OP_PING` reply (`<IIQ`) */
typedef struct {
    uint32_t engine_ready;     /* 1 when HG4 or mock engine is initialized */
    uint32_t pinned_ring_mode; /* enum cloverd_ring_alloc_mode_e */
    uint64_t uptime_ms;        /* Monotonic daemon uptime in milliseconds */
} cloverd_pong_t;

/* 24-byte `OP_PREFILL_GEN` request header (`<IIiffI`), followed by `int32_t prompt_ids[n_prompt_tokens]` */
typedef struct {
    uint32_t n_prompt_tokens;
    uint32_t max_new_tokens;
    int32_t  eos_token_id;
    float    temperature;
    float    top_p;
    uint32_t seed;
} cloverd_gen_req_t;

/*
 * 24-byte `OP_EMBED_SOFT` request header (`<IIIiff`), followed by:
 *   1. `int32_t token_ids[n_tokens]`
 *   2. `uint8_t is_soft[(n_tokens + 3) & ~3]` (non-zero selects continuous soft embedding row)
 *   3. `float   soft_embeds[n_soft_rows * embed_dim]` (packed rows for indices with `is_soft[t] != 0`)
 */
typedef struct {
    uint32_t n_tokens;
    uint32_t embed_dim;
    uint32_t max_new_tokens;
    int32_t  eos_token_id;
    float    temperature;
    float    top_p;
} cloverd_soft_req_t;

/* 32-byte structured telemetry trailer (`<IIfffIII`) appended right after stream sentinel */
typedef struct {
    uint32_t prefill_tok;
    uint32_t decode_tok;
    float    prefill_ms;
    float    decode_ms;
    float    decode_tok_s;
    uint32_t vram_used_mib;
    uint32_t ram_free_mib;
    uint32_t status_flags;
} cloverd_telemetry_t;

/* 48-byte `OP_BODY_TELEMETRY` snapshot (`<IIIIIIIIfffI`) */
typedef struct {
    uint32_t vram_used_mib;
    uint32_t vram_total_mib;
    uint32_t ram_free_mib;
    uint32_t ram_total_mib;
    uint32_t rss_mib;
    uint32_t active_requests;
    uint32_t pinned_ring_mode;
    uint32_t gpu_resident;
    float    decode_tok_s;
    float    prefill_tok_s;
    float    cpu_load_pct;
    uint32_t total_decode_tok;
} cloverd_body_telemetry_t;

#if defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(sizeof(cloverd_hdr_t)            == 16, "cloverd_hdr_t must be 16 bytes");
_Static_assert(sizeof(cloverd_pong_t)           == 16, "cloverd_pong_t must be 16 bytes");
_Static_assert(sizeof(cloverd_gen_req_t)        == 24, "cloverd_gen_req_t must be 24 bytes");
_Static_assert(sizeof(cloverd_soft_req_t)       == 24, "cloverd_soft_req_t must be 24 bytes");
_Static_assert(sizeof(cloverd_telemetry_t)      == 32, "cloverd_telemetry_t must be 32 bytes");
_Static_assert(sizeof(cloverd_body_telemetry_t) == 48, "cloverd_body_telemetry_t must be 48 bytes");
#endif

/* Dynamic `dlopen` C ABI for `libqwen4_35b_hg4.so` (`qwen4_35b_hg4_engine.c`) */
typedef int  (*qwen4_hg4_init_fn)(const char *hg4_dir);
typedef void (*qwen4_hg4_cache_reset_fn)(void);
typedef int  (*qwen4_hg4_is_gpu_resident_fn)(void);
typedef int  (*qwen4_hg4_cache_feed_fn)(
    const int *token_ids, int n_tokens, float *out_last_hidden, float *out_last_logits
);
typedef int  (*qwen4_hg4_cache_feed_argmax_fn)(
    const int *token_ids, int n_tokens, int *out_best_tok
);
typedef int  (*qwen4_hg4_cache_feed_sample_fn)(
    const int *token_ids, int n_tokens, float temperature, float top_p, uint64_t seed, int *out_token
);
typedef int  (*qwen4_hg4_has_mtp_fn)(void);
typedef int  (*qwen4_hg4_decode_step_mtp_fn)(
    int cur_tok, float temperature, float top_p, uint64_t seed,
    int *out_tok0, int *out_tok1, int *out_n_tokens
);
typedef int  (*qwen4_hg4_rollback_mtp_bonus_fn)(void);
typedef int  (*qwen4_hg4_cache_feed_mixed_embeds_fn)(
    const int *token_ids, const float *soft_embeds, const unsigned char *is_soft,
    int n_tokens, float *out_last_hidden, float *out_last_logits
);

/* Dynamic `dlopen` C ABI for `libcloverd_ptx.so` (`cloverd_ptx_kernels.cu`) */
typedef int  (*cloverd_ptx_alloc_mapped_fn)(size_t bytes, void **out_host_ptr, void **out_dev_ptr);
typedef void (*cloverd_ptx_free_mapped_fn)(void *host_ptr);
typedef int  (*cloverd_ptx_vram_info_fn)(uint32_t *out_used_mib, uint32_t *out_total_mib);
typedef int  (*cloverd_ptx_sample_to_ring_fn)(
    const float *d_logits, int vocab_size, float temperature, float top_p, uint64_t rng_seed,
    int32_t *d_mapped_token_slot, uint32_t *d_mapped_seq_slot, uint32_t seq_val, void *cuda_stream
);

#ifdef __cplusplus
}
#endif

#endif /* CLOVERD_H */
