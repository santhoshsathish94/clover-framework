/*
 * cloverd.c — Zero-Python Standalone C11 Brain Daemon (`tsock://` + HTTP Telemetry)
 * (`clover-ai-system/src/cloverd/cloverd.c`)
 *
 * Primary target: Linux `gcc -std=c11 -O3 -march=native -pthread -ldl -lm` (+ optional `libcloverd_ptx.so`
 * on Vast.ai `80.15.7.37` RTX 3090 / 4090 nodes). Includes clean `_WIN32` Winsock2 + Win32 shim so
 * developer workstations and CI compile the exact same C11 source cleanly.
 *
 * Endpoints:
 *   - `--tsock-port 8789`: Persistent `TCP_NODELAY` binary `CLTS` v1 server (`4 B/tok` zero-JSON stream)
 *   - `--http-port  8791`: Zero-dependency HTTP `/health`, `/metrics`, and `/v1/models`
 */
#ifndef _WIN32
#define _GNU_SOURCE
#endif

#include <ctype.h>
#include <errno.h>
#include <math.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
#ifdef _MSC_VER
#pragma comment(lib, "ws2_32.lib")
#endif
typedef SOCKET cloverd_sock_t;
#define CLOVERD_INVALID_SOCK INVALID_SOCKET
#define cloverd_close_sock(s) closesocket(s)
typedef CRITICAL_SECTION cloverd_mutex_t;
static void cloverd_mutex_init(cloverd_mutex_t *m)   { InitializeCriticalSection(m); }
static void cloverd_mutex_lock(cloverd_mutex_t *m)   { EnterCriticalSection(m); }
static void cloverd_mutex_unlock(cloverd_mutex_t *m) { LeaveCriticalSection(m); }
#else
#include <arpa/inet.h>
#include <dlfcn.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <pthread.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <unistd.h>
typedef int cloverd_sock_t;
#define CLOVERD_INVALID_SOCK (-1)
#define cloverd_close_sock(s) close(s)
typedef pthread_mutex_t cloverd_mutex_t;
static void cloverd_mutex_init(cloverd_mutex_t *m)   { pthread_mutex_init(m, NULL); }
static void cloverd_mutex_lock(cloverd_mutex_t *m)   { pthread_mutex_lock(m); }
static void cloverd_mutex_unlock(cloverd_mutex_t *m) { pthread_mutex_unlock(m); }
#endif

#include "cloverd.h"
#include "cloverd_ring.h"
#include "cloverd_avx_unpack.h"

/* ============================================================================================
 * Portable Monotonic Clock, Microsecond Sleep, Dynamic Library Loader & `/proc` Host Telemetry
 * ============================================================================================ */

static double cloverd_now_ms(void) {
#ifdef _WIN32
    static LARGE_INTEGER freq = {0};
    if (freq.QuadPart == 0) QueryPerformanceFrequency(&freq);
    LARGE_INTEGER cnt;
    QueryPerformanceCounter(&cnt);
    return (double)cnt.QuadPart * 1000.0 / (double)freq.QuadPart;
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
#endif
}

static void cloverd_sleep_us(uint32_t us) {
    if (us == 0) return;
#ifdef _WIN32
    DWORD ms = us / 1000u;
    Sleep(ms > 0 ? ms : 1u);
#else
    struct timespec req;
    req.tv_sec  = (time_t)(us / 1000000u);
    req.tv_nsec = (long)((us % 1000000u) * 1000u);
    nanosleep(&req, NULL);
#endif
}

static void *cloverd_dlopen(const char *path) {
    if (!path || !path[0]) return NULL;
#ifdef _WIN32
    return (void *)LoadLibraryA(path);
#else
    return dlopen(path, RTLD_NOW | RTLD_LOCAL);
#endif
}

static void *cloverd_dlsym(void *handle, const char *sym) {
    if (!handle || !sym) return NULL;
#ifdef _WIN32
    return (void *)GetProcAddress((HMODULE)handle, sym);
#else
    return dlsym(handle, sym);
#endif
}

typedef struct {
    uint32_t ram_free_mib;
    uint32_t ram_total_mib;
    uint32_t rss_mib;
    float    cpu_load_pct;
} cloverd_host_stats_t;

static void cloverd_read_host_stats(cloverd_host_stats_t *out) {
    memset(out, 0, sizeof(*out));
#ifdef _WIN32
    MEMORYSTATUSEX ms;
    memset(&ms, 0, sizeof(ms));
    ms.dwLength = sizeof(ms);
    if (GlobalMemoryStatusEx(&ms)) {
        out->ram_total_mib = (uint32_t)(ms.ullTotalPhys >> 20);
        out->ram_free_mib  = (uint32_t)(ms.ullAvailPhys >> 20);
    }
#else
    FILE *fm = fopen("/proc/meminfo", "r");
    if (fm) {
        char line[256];
        unsigned long long mem_total_kb = 0, mem_avail_kb = 0, mem_free_kb = 0;
        while (fgets(line, sizeof(line), fm)) {
            if (strncmp(line, "MemTotal:", 9) == 0) {
                sscanf(line + 9, "%llu", &mem_total_kb);
            } else if (strncmp(line, "MemAvailable:", 13) == 0) {
                sscanf(line + 13, "%llu", &mem_avail_kb);
            } else if (strncmp(line, "MemFree:", 8) == 0) {
                sscanf(line + 8, "%llu", &mem_free_kb);
            }
        }
        fclose(fm);
        out->ram_total_mib = (uint32_t)(mem_total_kb >> 10);
        out->ram_free_mib  = (uint32_t)((mem_avail_kb ? mem_avail_kb : mem_free_kb) >> 10);
    }

    FILE *fs = fopen("/proc/self/status", "r");
    if (fs) {
        char line[256];
        unsigned long long rss_kb = 0;
        while (fgets(line, sizeof(line), fs)) {
            if (strncmp(line, "VmRSS:", 6) == 0) {
                sscanf(line + 6, "%llu", &rss_kb);
                break;
            }
        }
        fclose(fs);
        out->rss_mib = (uint32_t)(rss_kb >> 10);
    }

    FILE *fl = fopen("/proc/loadavg", "r");
    if (fl) {
        float load1 = 0.0f;
        if (fscanf(fl, "%f", &load1) == 1) {
            long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
            if (ncpu < 1) ncpu = 1;
            float pct = (load1 * 100.0f) / (float)ncpu;
            if (pct > 100.0f) pct = 100.0f;
            if (pct < 0.0f) pct = 0.0f;
            out->cpu_load_pct = pct;
        }
        fclose(fl);
    }
#endif
}

/* ============================================================================================
 * Global Daemon State
 * ============================================================================================ */

typedef struct {
    volatile int                   running;
    char                           bind_host[128];
    int                            tsock_port;
    int                            http_port;
    int                            bound_tsock_port;
    int                            bound_http_port;
    char                           model_id[128];
    char                           model_dir[1024];
    char                           engine_so_path[1024];
    char                           ptx_so_path[1024];
    char                           port_file[1024];
    int                            mock_engine;
    uint32_t                       mock_step_us;
    double                         start_time_ms;

    /* Loaded `libqwen4_35b_hg4.so` handles */
    void                          *engine_dl;
    int                            engine_ready;
    qwen4_hg4_init_fn              fn_init;
    qwen4_hg4_cache_reset_fn       fn_reset;
    qwen4_hg4_is_gpu_resident_fn   fn_is_gpu;
    qwen4_hg4_cache_feed_fn        fn_feed;
    qwen4_hg4_cache_feed_argmax_fn fn_feed_argmax;
    qwen4_hg4_cache_feed_sample_fn fn_feed_sample;
    qwen4_hg4_has_mtp_fn           fn_has_mtp;
    qwen4_hg4_decode_step_mtp_fn   fn_decode_mtp;
    qwen4_hg4_rollback_mtp_bonus_fn fn_rollback_mtp;
    qwen4_hg4_cache_feed_mixed_embeds_fn fn_feed_mixed;

    /* Optional `libcloverd_ptx.so` handles */
    void                          *ptx_dl;
    cloverd_ptx_alloc_mapped_fn    fn_ptx_alloc;
    cloverd_ptx_free_mapped_fn     fn_ptx_free;
    cloverd_ptx_vram_info_fn       fn_ptx_vram;
    cloverd_ptx_sample_to_ring_fn  fn_ptx_sample;

    /* 64 KiB Pinned Zero-Copy SPSC Token Ring + Inference Lock */
    cloverd_ring_t                 ring;
    cloverd_mutex_t                engine_mu;
    cloverd_mutex_t                stats_mu;

    /* Live atomic / mutex-guarded telemetry metrics */
    volatile uint32_t              active_requests;
    uint64_t                       total_requests;
    uint64_t                       total_prefill_tok;
    uint64_t                       total_decode_tok;
    float                          last_decode_tok_s;
    float                          ema_decode_tok_s;
    float                          last_prefill_tok_s;

    /* Deterministic synthetic HG4-16R tile for `--mock-engine` AVX2/LUT exercising */
    uint8_t                        mock_tile[1024];
    uint16_t                       mock_scales[16];

    cloverd_sock_t                 tsock_listen_fd;
    cloverd_sock_t                 http_listen_fd;
} cloverd_state_t;

static cloverd_state_t g_srv;

static void cloverd_sig_handler(int sig) {
    (void)sig;
    g_srv.running = 0;
    if (g_srv.tsock_listen_fd != CLOVERD_INVALID_SOCK) {
        cloverd_close_sock(g_srv.tsock_listen_fd);
        g_srv.tsock_listen_fd = CLOVERD_INVALID_SOCK;
    }
    if (g_srv.http_listen_fd != CLOVERD_INVALID_SOCK) {
        cloverd_close_sock(g_srv.http_listen_fd);
        g_srv.http_listen_fd = CLOVERD_INVALID_SOCK;
    }
}

static void cloverd_query_vram(uint32_t *used_mib, uint32_t *total_mib) {
    *used_mib  = 0;
    *total_mib = 0;
    if (g_srv.fn_ptx_vram && g_srv.fn_ptx_vram(used_mib, total_mib) == 0) {
        return;
    }
}

static int cloverd_is_gpu_resident(void) {
    if (g_srv.fn_is_gpu) return g_srv.fn_is_gpu() ? 1 : 0;
    return 0;
}

/* ============================================================================================
 * Socket Framing Helpers (`TCP_NODELAY`, Exact Read/Write)
 * ============================================================================================ */

static int sock_send_all(cloverd_sock_t fd, const void *buf, size_t len) {
    const char *p = (const char *)buf;
    size_t sent = 0;
    while (sent < len) {
#ifdef _WIN32
        int n = send(fd, p + sent, (int)(len - sent), 0);
#else
        ssize_t n = send(fd, p + sent, len - sent, MSG_NOSIGNAL);
#endif
        if (n <= 0) {
#ifndef _WIN32
            if (n < 0 && errno == EINTR) continue;
#endif
            return -1;
        }
        sent += (size_t)n;
    }
    return 0;
}

static int sock_recv_exact(cloverd_sock_t fd, void *buf, size_t len) {
    char *p = (char *)buf;
    size_t got = 0;
    while (got < len) {
#ifdef _WIN32
        int n = recv(fd, p + got, (int)(len - got), 0);
#else
        ssize_t n = recv(fd, p + got, len - got, 0);
#endif
        if (n <= 0) {
#ifndef _WIN32
            if (n < 0 && errno == EINTR) continue;
#endif
            return -1;
        }
        got += (size_t)n;
    }
    return 0;
}

static int send_clts_reply(
    cloverd_sock_t fd, uint8_t opcode, uint16_t flags, uint32_t req_id,
    const void *payload, uint32_t payload_len
) {
    cloverd_hdr_t hdr;
    memcpy(hdr.magic, CLOVERD_MAGIC_STR, 4);
    hdr.version     = CLOVERD_PROTO_VERSION;
    hdr.opcode      = opcode;
    hdr.flags       = flags;
    hdr.req_id      = req_id;
    hdr.payload_len = payload_len;
    if (sock_send_all(fd, &hdr, sizeof(hdr)) != 0) return -1;
    if (payload_len > 0 && payload != NULL) {
        if (sock_send_all(fd, payload, payload_len) != 0) return -1;
    }
    return 0;
}

static int send_clts_error(cloverd_sock_t fd, uint32_t req_id, const char *msg) {
    uint32_t len = msg ? (uint32_t)strlen(msg) : 0u;
    return send_clts_reply(fd, OP_ERROR, CLOVERD_FLAG_ERROR, req_id, msg, len);
}

/* ============================================================================================
 * CPU Top-P / Temperature Sampler + Deterministic Mock Step Using `cloverd_avx_unpack.h`
 * ============================================================================================ */

static uint64_t splitmix64_next(uint64_t *state) {
    uint64_t z = (*state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static int32_t sample_cpu_logits(
    const float *logits, int vocab_size, float temperature, float top_p, uint64_t *rng_state
) {
    if (temperature <= 1e-5f || top_p <= 0.0f) {
        return cloverd_cpu_argmax_f32(logits, vocab_size);
    }
    /* Keep top-64 candidates for fast exact nucleus sampling without sorting 248,320 floats */
    enum { K = 64 };
    float   top_v[K];
    int32_t top_i[K];
    for (int k = 0; k < K; k++) { top_v[k] = -1e30f; top_i[k] = 0; }

    for (int i = 0; i < vocab_size; i++) {
        float v = logits[i];
        if (v > top_v[K - 1]) {
            int pos = K - 1;
            while (pos > 0 && v > top_v[pos - 1]) {
                top_v[pos] = top_v[pos - 1];
                top_i[pos] = top_i[pos - 1];
                pos--;
            }
            top_v[pos] = v;
            top_i[pos] = i;
        }
    }
    float inv_t = 1.0f / temperature;
    float max_v = top_v[0];
    float probs[K];
    float cum = 0.0f;
    int   n_keep = 0;
    for (int k = 0; k < K; k++) {
        float p = expf((top_v[k] - max_v) * inv_t);
        probs[k] = p;
        cum += p;
        n_keep++;
        if (top_p < 1.0f && k >= 1 && (cum / (cum + 1e-9f)) >= top_p) {
            /* Continue accumulating until normalized nucleus mass reaches top_p */
        }
    }
    float total_p = cum > 1e-20f ? cum : 1.0f;
    float kept_mass = 0.0f;
    int   cutoff = 0;
    for (int k = 0; k < n_keep; k++) {
        probs[k] /= total_p;
        kept_mass += probs[k];
        cutoff = k + 1;
        if (kept_mass >= top_p) break;
    }
    float u = (float)((splitmix64_next(rng_state) >> 40) & 0xFFFFFFULL) * (1.0f / 16777216.0f) * kept_mass;
    float acc = 0.0f;
    for (int k = 0; k < cutoff; k++) {
        acc += probs[k];
        if (u <= acc) return top_i[k];
    }
    return top_i[0];
}

/* Deterministic mock step exercising `cloverd_hg4_16r_tile_gemv` (`_mm256_shuffle_epi8` + FMA) */
static int32_t mock_engine_step_token(
    uint64_t ctx_hash, int step_idx, float temperature, uint32_t seed
) {
    float x128[128];
    uint64_t st = ctx_hash ^ ((uint64_t)(uint32_t)step_idx * 0xD6E8FEB86659FD93ULL);
    uint64_t folded = splitmix64_next(&st);
    for (int i = 0; i < 128; i++) {
        uint64_t r = splitmix64_next(&st);
        x128[i] = ((float)(int32_t)(r & 0xFFFFu) - 32768.0f) * (1.0f / 32768.0f);
    }
    float y16[16];
    memset(y16, 0, sizeof(y16));
    cloverd_hg4_16r_tile_gemv(g_srv.mock_tile, g_srv.mock_scales, CLOVERD_DEFAULT_LUT16_S8, x128, y16);

    int best_lane = cloverd_cpu_argmax_f32(y16, 16);
    uint32_t mix = (uint32_t)((folded ^ (folded >> 32)) & 0x7FFFFFFFu)
                 + (uint32_t)(step_idx * 131u) + (uint32_t)best_lane;
    if (temperature > 1e-5f && seed != 0u) {
        mix ^= (seed * 2654435761u + (uint32_t)step_idx);
    }
    /* Keep deterministic mock tokens cleanly inside `[100 .. 248000)` unless testing custom EOS */
    return (int32_t)(100u + (mix % (CLOVERD_VOCAB_QWEN4 - 500u)));
}

/* ============================================================================================
 * Core `OP_PREFILL_GEN` & `OP_EMBED_SOFT` Streaming Execution (`4 B/tok` + Sentinel + Trailer)
 * ============================================================================================ */

static int execute_streaming_generation(
    cloverd_sock_t fd,
    uint8_t reply_opcode,
    uint32_t req_id,
    const int32_t *prompt_ids,
    const uint8_t *is_soft,
    const float *soft_embeds_expanded,
    uint32_t soft_embed_dim,
    uint32_t n_prompt,
    uint32_t max_new_tokens,
    int32_t eos_token_id,
    float temperature,
    float top_p,
    uint32_t seed
) {
    uint16_t hdr_flags = CLOVERD_FLAG_STREAM | (g_srv.mock_engine ? CLOVERD_FLAG_MOCK : 0u);
    if (send_clts_reply(fd, reply_opcode, hdr_flags, req_id, NULL, 0u) != 0) {
        return -1;
    }

    cloverd_mutex_lock(&g_srv.stats_mu);
    g_srv.active_requests++;
    g_srv.total_requests++;
    cloverd_mutex_unlock(&g_srv.stats_mu);

    cloverd_mutex_lock(&g_srv.engine_mu);
    cloverd_ring_reset(&g_srv.ring, req_id);

    /* Copy prompt slice into zero-copy staging arena when it fits */
    if (n_prompt > 0 && n_prompt <= CLOVERD_STAGING_CAP_IDS && prompt_ids != NULL) {
        memcpy(g_srv.ring.host_region->staging, prompt_ids, (size_t)n_prompt * sizeof(int32_t));
    }

    int      stopped    = 0;
    int      engine_err = 0;
    uint32_t gen_count  = 0;
    int32_t  first_tok  = 0;
    uint64_t mock_hash  = 0xCBF29CE484222325ULL;
    uint64_t rng_state  = seed ? (uint64_t)seed : 0x243F6A8885A308D3ULL;
    float   *cpu_logits = NULL;
    int      greedy     = (temperature <= 1e-5f || top_p <= 0.0f);

    double t_pf0 = cloverd_now_ms();

    if (g_srv.mock_engine) {
        for (uint32_t i = 0; i < n_prompt; i++) {
            uint64_t v = prompt_ids ? (uint64_t)(uint32_t)prompt_ids[i] : 0ULL;
            if (is_soft && is_soft[i] && soft_embeds_expanded && soft_embed_dim > 0u) {
                const float *srow = &soft_embeds_expanded[(size_t)i * soft_embed_dim];
                for (uint32_t d = 0; d < soft_embed_dim; d++) {
                    uint32_t fbits = 0;
                    memcpy(&fbits, &srow[d], 4);
                    v = (v ^ ((uint64_t)fbits + 0x9E3779B97F4A7C15ULL)) * 0xBF58476D1CE4E5B9ULL;
                    v ^= (v >> 29);
                }
            }
            mock_hash ^= v;
            mock_hash = (mock_hash ^ (mock_hash >> 30)) * 0x100000001B3ULL;
        }
        first_tok = mock_engine_step_token(mock_hash, 0, temperature, seed);
    } else if (g_srv.engine_ready) {
        g_srv.fn_reset();
        if (is_soft != NULL && soft_embeds_expanded != NULL &&
            soft_embed_dim == CLOVERD_EMBED_DIM_QWEN4 && g_srv.fn_feed_mixed != NULL) {
            cpu_logits = (float *)malloc((size_t)CLOVERD_VOCAB_QWEN4 * sizeof(float));
            if (!cpu_logits ||
                g_srv.fn_feed_mixed((const int *)prompt_ids, soft_embeds_expanded, is_soft,
                                    (int)n_prompt, NULL, cpu_logits) < 0) {
                engine_err = 1;
            } else {
                first_tok = sample_cpu_logits(cpu_logits, CLOVERD_VOCAB_QWEN4, temperature, top_p, &rng_state);
            }
        } else if (greedy && g_srv.fn_feed_argmax != NULL) {
            int best = 0;
            if (g_srv.fn_feed_argmax((const int *)prompt_ids, (int)n_prompt, &best) < 0) {
                engine_err = 1;
            } else {
                first_tok = (int32_t)best;
            }
        } else if (!greedy && g_srv.fn_feed_sample != NULL) {
            int sampled = 0;
            if (g_srv.fn_feed_sample((const int *)prompt_ids, (int)n_prompt,
                                     temperature, top_p, rng_state, &sampled) < 0) {
                engine_err = 1;
            } else {
                first_tok = (int32_t)sampled;
            }
        } else if (g_srv.fn_feed != NULL) {
            cpu_logits = (float *)malloc((size_t)CLOVERD_VOCAB_QWEN4 * sizeof(float));
            if (!cpu_logits ||
                g_srv.fn_feed((const int *)prompt_ids, (int)n_prompt, NULL, cpu_logits) < 0) {
                engine_err = 1;
            } else {
                first_tok = sample_cpu_logits(cpu_logits, CLOVERD_VOCAB_QWEN4, temperature, top_p, &rng_state);
            }
        } else {
            engine_err = 1;
        }
    } else {
        engine_err = 1;
    }

    double prefill_ms = cloverd_now_ms() - t_pf0;
    if (prefill_ms < 1e-4) prefill_ms = 1e-4;

    double t_dec0 = cloverd_now_ms();
    int32_t cur_tok = first_tok;
    int32_t bonus_tok = -1;
    int     has_bonus = 0;
    int     sock_broken = 0;
    int     can_mtp = (!g_srv.mock_engine && g_srv.fn_has_mtp != NULL &&
                       g_srv.fn_decode_mtp != NULL && g_srv.fn_has_mtp() != 0 &&
                       (greedy || temperature <= 0.75f)) ? 1 : 0;

    if (!engine_err && max_new_tokens > 0) {
        for (uint32_t step = 0; step < max_new_tokens; step++) {
            if (cloverd_atomic_load_u32_acq(&g_srv.ring.host_region->prod.stop_flag) != 0u) {
                if (has_bonus && g_srv.fn_rollback_mtp) (void)g_srv.fn_rollback_mtp();
                stopped = 1;
                break;
            }

            /* Route every generated token through the 64 KiB pinned lock-free SPSC ring! */
            (void)cloverd_ring_push(&g_srv.ring, cur_tok);
            int32_t wire_tok = cur_tok;
            (void)cloverd_ring_pop(&g_srv.ring, &wire_tok);

            /* Stream raw 4-byte int32 token frame directly over TCP_NODELAY */
            if (sock_send_all(fd, &wire_tok, sizeof(int32_t)) != 0) {
                sock_broken = 1;
                break;
            }
            gen_count++;

            if (eos_token_id >= 0 && wire_tok == eos_token_id) {
                if (has_bonus && g_srv.fn_rollback_mtp) (void)g_srv.fn_rollback_mtp();
                break;
            }
            if (step + 1u >= max_new_tokens) {
                if (has_bonus && g_srv.fn_rollback_mtp) (void)g_srv.fn_rollback_mtp();
                break;
            }
            if (has_bonus) {
                cur_tok   = bonus_tok;
                has_bonus = 0;
                continue;
            }

            if (g_srv.mock_engine) {
                if (g_srv.mock_step_us > 0u) {
                    cloverd_sleep_us(g_srv.mock_step_us);
                }
                mock_hash = (mock_hash ^ (uint64_t)(uint32_t)wire_tok) * 0x100000001B3ULL;
                cur_tok = mock_engine_step_token(mock_hash, (int)(step + 1u), temperature, seed);
            } else if (can_mtp && (max_new_tokens - gen_count) >= 2u) {
                int t0_out = 0, t1_out = -1, n_acc = 0;
                uint64_t step_seed = rng_state + (uint64_t)gen_count;
                if (g_srv.fn_decode_mtp(
                        (int)wire_tok, greedy ? 0.0f : temperature, top_p, step_seed,
                        &t0_out, &t1_out, &n_acc) < 0) {
                    engine_err = 1;
                    break;
                }
                cur_tok = (int32_t)t0_out;
                if (n_acc == 2) {
                    bonus_tok = (int32_t)t1_out;
                    has_bonus = 1;
                }
            } else if (greedy && g_srv.fn_feed_argmax != NULL) {
                int in_t = (int)wire_tok;
                int best = 0;
                if (g_srv.fn_feed_argmax(&in_t, 1, &best) < 0) {
                    engine_err = 1;
                    break;
                }
                cur_tok = (int32_t)best;
            } else if (!greedy && g_srv.fn_feed_sample != NULL) {
                int in_t = (int)wire_tok;
                int sampled = 0;
                uint64_t step_seed = rng_state + (uint64_t)gen_count;
                if (g_srv.fn_feed_sample(&in_t, 1, temperature, top_p, step_seed, &sampled) < 0) {
                    engine_err = 1;
                    break;
                }
                cur_tok = (int32_t)sampled;
            } else if (g_srv.fn_feed != NULL) {
                if (!cpu_logits) {
                    cpu_logits = (float *)malloc((size_t)CLOVERD_VOCAB_QWEN4 * sizeof(float));
                }
                int in_t = (int)wire_tok;
                if (!cpu_logits || g_srv.fn_feed(&in_t, 1, NULL, cpu_logits) < 0) {
                    engine_err = 1;
                    break;
                }
                cur_tok = sample_cpu_logits(cpu_logits, CLOVERD_VOCAB_QWEN4, temperature, top_p, &rng_state);
            }
        }
    }

    double decode_ms = cloverd_now_ms() - t_dec0;
    if (decode_ms < 1e-4) decode_ms = 1e-4;
    if (cpu_logits) free(cpu_logits);

    cloverd_atomic_store_u32_rel(&g_srv.ring.host_region->cons.active_req_id, 0u);
    cloverd_mutex_unlock(&g_srv.engine_mu);

    float decode_tok_s  = gen_count > 0 ? (float)((double)gen_count * 1000.0 / decode_ms) : 0.0f;
    float prefill_tok_s = n_prompt > 0  ? (float)((double)n_prompt  * 1000.0 / prefill_ms) : 0.0f;

    uint32_t vram_used = 0, vram_tot = 0;
    cloverd_query_vram(&vram_used, &vram_tot);
    cloverd_host_stats_t hst;
    cloverd_read_host_stats(&hst);

    uint32_t tflags = CLOVERD_TELEM_OK;
    if (stopped) tflags |= CLOVERD_TELEM_STOPPED;
    if (cloverd_is_gpu_resident()) tflags |= CLOVERD_TELEM_GPU_RESIDENT;
    if (g_srv.ring.alloc_mode == CLOVERD_RING_ALLOC_CUDA_MAPPED) tflags |= CLOVERD_TELEM_CUDA_PINNED;
    else if (g_srv.ring.alloc_mode == CLOVERD_RING_ALLOC_MLOCKED) tflags |= CLOVERD_TELEM_MLOCKED_RING;
    if (g_srv.mock_engine) tflags |= CLOVERD_TELEM_MOCK_ENGINE;

    cloverd_telemetry_t trailer;
    trailer.prefill_tok   = n_prompt;
    trailer.decode_tok    = gen_count;
    trailer.prefill_ms    = (float)prefill_ms;
    trailer.decode_ms     = (float)decode_ms;
    trailer.decode_tok_s  = decode_tok_s;
    trailer.vram_used_mib = vram_used;
    trailer.ram_free_mib  = hst.ram_free_mib;
    trailer.status_flags  = tflags;

    cloverd_mutex_lock(&g_srv.stats_mu);
    if (g_srv.active_requests > 0) g_srv.active_requests--;
    g_srv.total_prefill_tok += n_prompt;
    g_srv.total_decode_tok  += gen_count;
    if (gen_count > 0) {
        g_srv.last_decode_tok_s = decode_tok_s;
        g_srv.ema_decode_tok_s  = (g_srv.ema_decode_tok_s <= 0.0f)
                                      ? decode_tok_s
                                      : (0.7f * g_srv.ema_decode_tok_s + 0.3f * decode_tok_s);
    }
    if (n_prompt > 0) {
        g_srv.last_prefill_tok_s = prefill_tok_s;
    }
    cloverd_mutex_unlock(&g_srv.stats_mu);

    if (sock_broken) return -1;

    int32_t sentinel = engine_err ? CLOVERD_STREAM_ERROR
                                  : (stopped ? CLOVERD_STREAM_STOPPED : CLOVERD_STREAM_END);
    if (sock_send_all(fd, &sentinel, sizeof(int32_t)) != 0) return -1;
    if (sock_send_all(fd, &trailer, sizeof(trailer)) != 0) return -1;
    return 0;
}

/* ============================================================================================
 * Binary `CLTS` Client Connection Worker
 * ============================================================================================ */

typedef struct {
    cloverd_sock_t fd;
} client_ctx_t;

#ifdef _WIN32
static DWORD WINAPI tsock_client_thread(LPVOID arg)
#else
static void *tsock_client_thread(void *arg)
#endif
{
    client_ctx_t *ctx = (client_ctx_t *)arg;
    cloverd_sock_t fd = ctx->fd;
    free(ctx);

    int one = 1;
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, (const char *)&one, sizeof(one));
    setsockopt(fd, SOL_SOCKET, SO_KEEPALIVE, (const char *)&one, sizeof(one));

    while (g_srv.running) {
        cloverd_hdr_t hdr;
        if (sock_recv_exact(fd, &hdr, sizeof(hdr)) != 0) {
            break;
        }
        if (memcmp(hdr.magic, CLOVERD_MAGIC_STR, 4) != 0 || hdr.version != CLOVERD_PROTO_VERSION) {
            (void)send_clts_error(fd, hdr.req_id, "invalid CLTS magic or protocol version");
            break;
        }
        if (hdr.payload_len > CLOVERD_MAX_PAYLOAD_BYTES) {
            (void)send_clts_error(fd, hdr.req_id, "payload_len exceeds CLOVERD_MAX_PAYLOAD_BYTES");
            break;
        }

        uint8_t *payload = NULL;
        if (hdr.payload_len > 0) {
            payload = (uint8_t *)malloc(hdr.payload_len);
            if (!payload) {
                (void)send_clts_error(fd, hdr.req_id, "out of memory reading payload");
                break;
            }
            if (sock_recv_exact(fd, payload, hdr.payload_len) != 0) {
                free(payload);
                break;
            }
        }

        int rc = 0;
        switch (hdr.opcode) {
            case OP_PING: {
                cloverd_pong_t pong;
                pong.engine_ready     = (g_srv.engine_ready || g_srv.mock_engine) ? 1u : 0u;
                pong.pinned_ring_mode = (uint32_t)g_srv.ring.alloc_mode;
                pong.uptime_ms        = (uint64_t)(cloverd_now_ms() - g_srv.start_time_ms);
                rc = send_clts_reply(fd, OP_PING, 0u, hdr.req_id, &pong, sizeof(pong));
                break;
            }
            case OP_PREFILL_GEN: {
                if (hdr.payload_len < sizeof(cloverd_gen_req_t)) {
                    rc = send_clts_error(fd, hdr.req_id, "short OP_PREFILL_GEN header");
                    break;
                }
                cloverd_gen_req_t req;
                memcpy(&req, payload, sizeof(req));
                size_t need_b = sizeof(cloverd_gen_req_t) + (size_t)req.n_prompt_tokens * sizeof(int32_t);
                if (req.n_prompt_tokens == 0 || hdr.payload_len != need_b) {
                    rc = send_clts_error(fd, hdr.req_id, "OP_PREFILL_GEN token buffer size mismatch");
                    break;
                }
                const int32_t *pids = (const int32_t *)(payload + sizeof(cloverd_gen_req_t));
                rc = execute_streaming_generation(
                    fd, OP_PREFILL_GEN, hdr.req_id,
                    pids, NULL, NULL, 0u,
                    req.n_prompt_tokens, req.max_new_tokens,
                    req.eos_token_id, req.temperature, req.top_p, req.seed
                );
                break;
            }
            case OP_EMBED_SOFT: {
                if (hdr.payload_len < sizeof(cloverd_soft_req_t)) {
                    rc = send_clts_error(fd, hdr.req_id, "short OP_EMBED_SOFT header");
                    break;
                }
                cloverd_soft_req_t req;
                memcpy(&req, payload, sizeof(req));
                if (req.n_tokens == 0 || req.embed_dim == 0 || req.embed_dim > 16384u) {
                    rc = send_clts_error(fd, hdr.req_id, "invalid OP_EMBED_SOFT dimensions");
                    break;
                }
                size_t ids_b  = (size_t)req.n_tokens * sizeof(int32_t);
                size_t mask_b = ((size_t)req.n_tokens + 3u) & ~(size_t)3u;
                if (hdr.payload_len < sizeof(cloverd_soft_req_t) + ids_b + mask_b) {
                    rc = send_clts_error(fd, hdr.req_id, "truncated OP_EMBED_SOFT mask");
                    break;
                }
                const int32_t *pids    = (const int32_t *)(payload + sizeof(cloverd_soft_req_t));
                const uint8_t *is_soft = payload + sizeof(cloverd_soft_req_t) + ids_b;
                size_t n_soft = 0;
                for (uint32_t t = 0; t < req.n_tokens; t++) {
                    if (is_soft[t]) n_soft++;
                }
                size_t soft_b = n_soft * (size_t)req.embed_dim * sizeof(float);
                if (hdr.payload_len != sizeof(cloverd_soft_req_t) + ids_b + mask_b + soft_b) {
                    rc = send_clts_error(fd, hdr.req_id, "OP_EMBED_SOFT soft tensor byte length mismatch");
                    break;
                }
                const float *packed_soft = (const float *)(is_soft + mask_b);
                float *expanded_soft = NULL;
                if (n_soft > 0) {
                    size_t stride = (size_t)req.embed_dim;
                    expanded_soft = (float *)calloc((size_t)req.n_tokens * stride, sizeof(float));
                    if (!expanded_soft) {
                        rc = send_clts_error(fd, hdr.req_id, "OOM expanding soft embeddings");
                        break;
                    }
                    size_t s_cur = 0;
                    for (uint32_t t = 0; t < req.n_tokens; t++) {
                        if (is_soft[t]) {
                            memcpy(expanded_soft + (size_t)t * stride,
                                   packed_soft + s_cur * stride,
                                   stride * sizeof(float));
                            s_cur++;
                        }
                    }
                }
                rc = execute_streaming_generation(
                    fd, OP_EMBED_SOFT, hdr.req_id,
                    pids, is_soft, expanded_soft, req.embed_dim,
                    req.n_tokens, req.max_new_tokens,
                    req.eos_token_id, req.temperature, req.top_p, 0u
                );
                free(expanded_soft);
                break;
            }
            case OP_BODY_TELEMETRY: {
                uint32_t vram_used = 0, vram_tot = 0;
                cloverd_query_vram(&vram_used, &vram_tot);
                cloverd_host_stats_t hst;
                cloverd_read_host_stats(&hst);

                cloverd_body_telemetry_t bt;
                memset(&bt, 0, sizeof(bt));
                bt.vram_used_mib    = vram_used;
                bt.vram_total_mib   = vram_tot;
                bt.ram_free_mib     = hst.ram_free_mib;
                bt.ram_total_mib    = hst.ram_total_mib;
                bt.rss_mib          = hst.rss_mib;
                bt.pinned_ring_mode = (uint32_t)g_srv.ring.alloc_mode;
                bt.gpu_resident     = (uint32_t)cloverd_is_gpu_resident();
                bt.cpu_load_pct     = hst.cpu_load_pct;

                cloverd_mutex_lock(&g_srv.stats_mu);
                bt.active_requests  = g_srv.active_requests;
                bt.decode_tok_s     = g_srv.last_decode_tok_s;
                bt.prefill_tok_s    = g_srv.last_prefill_tok_s;
                bt.total_decode_tok = (uint32_t)(g_srv.total_decode_tok & 0xFFFFFFFFu);
                cloverd_mutex_unlock(&g_srv.stats_mu);

                rc = send_clts_reply(fd, OP_BODY_TELEMETRY, 0u, hdr.req_id, &bt, sizeof(bt));
                break;
            }
            case OP_STOP: {
                uint32_t active_id = cloverd_atomic_load_u32_acq(&g_srv.ring.host_region->cons.active_req_id);
                uint32_t stopped_n = 0u;
                if (active_id != 0u && (hdr.req_id == 0u || hdr.req_id == active_id)) {
                    cloverd_atomic_store_u32_rel(&g_srv.ring.host_region->prod.stop_flag, 1u);
                    stopped_n = 1u;
                }
                rc = send_clts_reply(fd, OP_STOP, 0u, hdr.req_id, &stopped_n, sizeof(stopped_n));
                break;
            }
            default:
                rc = send_clts_error(fd, hdr.req_id, "unknown CLTS opcode");
                break;
        }

        free(payload);
        if (rc != 0) break;
    }

    cloverd_close_sock(fd);
#ifdef _WIN32
    return 0;
#else
    return NULL;
#endif
}

/* ============================================================================================
 * Lightweight HTTP/1.1 Server (`/health`, `/metrics`, `/v1/models`) on `--http-port 8791`
 * ============================================================================================ */

static void send_http_json(cloverd_sock_t fd, int status_code, const char *status_text, const char *json_body) {
    char hdr[512];
    size_t body_len = json_body ? strlen(json_body) : 0u;
    int n = snprintf(
        hdr, sizeof(hdr),
        "HTTP/1.1 %d %s\r\n"
        "Content-Type: application/json; charset=utf-8\r\n"
        "Content-Length: %zu\r\n"
        "Cache-Control: no-store\r\n"
        "Connection: close\r\n"
        "\r\n",
        status_code, status_text, body_len
    );
    if (n > 0) {
        (void)sock_send_all(fd, hdr, (size_t)n);
        if (body_len > 0) (void)sock_send_all(fd, json_body, body_len);
    }
}

#ifdef _WIN32
static DWORD WINAPI http_client_thread(LPVOID arg)
#else
static void *http_client_thread(void *arg)
#endif
{
    client_ctx_t *ctx = (client_ctx_t *)arg;
    cloverd_sock_t fd = ctx->fd;
    free(ctx);

    char req_buf[4096];
    size_t used = 0;
    while (used + 1 < sizeof(req_buf)) {
#ifdef _WIN32
        int n = recv(fd, req_buf + used, (int)(sizeof(req_buf) - 1 - used), 0);
#else
        ssize_t n = recv(fd, req_buf + used, sizeof(req_buf) - 1 - used, 0);
#endif
        if (n <= 0) break;
        used += (size_t)n;
        req_buf[used] = '\0';
        if (strstr(req_buf, "\r\n\r\n") != NULL || strstr(req_buf, "\n\n") != NULL) break;
    }
    req_buf[used] = '\0';

    char method[16] = {0};
    char path[256]  = {0};
    sscanf(req_buf, "%15s %255s", method, path);
    char *qmark = strchr(path, '?');
    if (qmark) *qmark = '\0';

    if (strcmp(method, "GET") != 0 && strcmp(method, "HEAD") != 0) {
        send_http_json(fd, 405, "Method Not Allowed", "{\"error\":\"method_not_allowed\"}");
        cloverd_close_sock(fd);
#ifdef _WIN32
        return 0;
#else
        return NULL;
#endif
    }

    uint32_t vram_used = 0, vram_tot = 0;
    cloverd_query_vram(&vram_used, &vram_tot);
    cloverd_host_stats_t hst;
    cloverd_read_host_stats(&hst);
    double uptime_s = (cloverd_now_ms() - g_srv.start_time_ms) / 1000.0;

    uint32_t active_req = 0;
    uint64_t tot_req = 0, tot_pf = 0, tot_dec = 0;
    float last_tps = 0.0f, ema_tps = 0.0f, pf_tps = 0.0f;

    cloverd_mutex_lock(&g_srv.stats_mu);
    active_req = g_srv.active_requests;
    tot_req    = g_srv.total_requests;
    tot_pf     = g_srv.total_prefill_tok;
    tot_dec    = g_srv.total_decode_tok;
    last_tps   = g_srv.last_decode_tok_s;
    ema_tps    = g_srv.ema_decode_tok_s;
    pf_tps     = g_srv.last_prefill_tok_s;
    cloverd_mutex_unlock(&g_srv.stats_mu);

    char body[2048];
    if (strcmp(path, "/health") == 0) {
        snprintf(
            body, sizeof(body),
            "{"
            "\"status\":\"ok\","
            "\"daemon\":\"cloverd\","
            "\"protocol\":\"CLTS/1\","
            "\"engine_mode\":\"%s\","
            "\"engine_ready\":%s,"
            "\"gpu_resident\":%s,"
            "\"model_id\":\"%s\","
            "\"tsock_port\":%d,"
            "\"http_port\":%d,"
            "\"active_requests\":%u,"
            "\"pinned_ring\":{\"bytes\":%u,\"mode\":\"%s\",\"cuda_mapped\":%s},"
            "\"uptime_s\":%.3f"
            "}",
            g_srv.mock_engine ? "mock" : "qwen4_hg4",
            (g_srv.engine_ready || g_srv.mock_engine) ? "true" : "false",
            cloverd_is_gpu_resident() ? "true" : "false",
            g_srv.model_id,
            g_srv.bound_tsock_port,
            g_srv.bound_http_port,
            active_req,
            (unsigned int)CLOVERD_PINNED_RING_BYTES,
            cloverd_ring_mode_name(g_srv.ring.alloc_mode),
            (g_srv.ring.alloc_mode == CLOVERD_RING_ALLOC_CUDA_MAPPED) ? "true" : "false",
            uptime_s
        );
        send_http_json(fd, 200, "OK", body);
    } else if (strcmp(path, "/metrics") == 0) {
        snprintf(
            body, sizeof(body),
            "{"
            "\"decode_tok_s\":%.2f,"
            "\"ema_decode_tok_s\":%.2f,"
            "\"prefill_tok_s\":%.2f,"
            "\"active_requests\":%u,"
            "\"total_requests\":%llu,"
            "\"total_prefill_tok\":%llu,"
            "\"total_decode_tok\":%llu,"
            "\"pinned_ring\":{"
              "\"bytes\":%u,"
              "\"token_capacity\":%u,"
              "\"mode\":\"%s\","
              "\"mode_code\":%d,"
              "\"cuda_mapped\":%s"
            "},"
            "\"vram_used_mib\":%u,"
            "\"vram_total_mib\":%u,"
            "\"ram_free_mib\":%u,"
            "\"ram_total_mib\":%u,"
            "\"rss_mib\":%u,"
            "\"cpu_load_pct\":%.2f,"
            "\"uptime_s\":%.3f"
            "}",
            last_tps,
            ema_tps,
            pf_tps,
            active_req,
            (unsigned long long)tot_req,
            (unsigned long long)tot_pf,
            (unsigned long long)tot_dec,
            (unsigned int)CLOVERD_PINNED_RING_BYTES,
            (unsigned int)CLOVERD_RING_TOKEN_CAP,
            cloverd_ring_mode_name(g_srv.ring.alloc_mode),
            g_srv.ring.alloc_mode,
            (g_srv.ring.alloc_mode == CLOVERD_RING_ALLOC_CUDA_MAPPED) ? "true" : "false",
            vram_used,
            vram_tot,
            hst.ram_free_mib,
            hst.ram_total_mib,
            hst.rss_mib,
            hst.cpu_load_pct,
            uptime_s
        );
        send_http_json(fd, 200, "OK", body);
    } else if (strcmp(path, "/v1/models") == 0) {
        snprintf(
            body, sizeof(body),
            "{"
            "\"object\":\"list\","
            "\"data\":[{"
              "\"id\":\"%s\","
              "\"object\":\"model\","
              "\"owned_by\":\"cloverd\","
              "\"vocab_size\":%d,"
              "\"transport\":\"tsock://%s:%d\""
            "}]"
            "}",
            g_srv.model_id,
            CLOVERD_VOCAB_QWEN4,
            g_srv.bind_host,
            g_srv.bound_tsock_port
        );
        send_http_json(fd, 200, "OK", body);
    } else {
        send_http_json(fd, 404, "Not Found", "{\"error\":\"not_found\"}");
    }

    cloverd_close_sock(fd);
#ifdef _WIN32
    return 0;
#else
    return NULL;
#endif
}

/* ============================================================================================
 * Listener Binding & Detached Accept Loops
 * ============================================================================================ */

static cloverd_sock_t create_listen_socket(const char *host, int port, int *out_bound_port) {
    cloverd_sock_t s = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (s == CLOVERD_INVALID_SOCK) return CLOVERD_INVALID_SOCK;

    int one = 1;
    setsockopt(s, SOL_SOCKET, SO_REUSEADDR, (const char *)&one, sizeof(one));

    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_port   = htons((uint16_t)port);
    if (!host || strcmp(host, "0.0.0.0") == 0 || strcmp(host, "*") == 0) {
        addr.sin_addr.s_addr = htonl(INADDR_ANY);
    } else if (strcmp(host, "localhost") == 0) {
        addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    } else {
        if (inet_pton(AF_INET, host, &addr.sin_addr) != 1) {
            cloverd_close_sock(s);
            return CLOVERD_INVALID_SOCK;
        }
    }

    if (bind(s, (struct sockaddr *)&addr, sizeof(addr)) != 0) {
        cloverd_close_sock(s);
        return CLOVERD_INVALID_SOCK;
    }
    if (listen(s, 64) != 0) {
        cloverd_close_sock(s);
        return CLOVERD_INVALID_SOCK;
    }

    struct sockaddr_in bound;
#ifdef _WIN32
    int blen = (int)sizeof(bound);
#else
    socklen_t blen = (socklen_t)sizeof(bound);
#endif
    if (getsockname(s, (struct sockaddr *)&bound, &blen) == 0 && out_bound_port) {
        *out_bound_port = (int)ntohs(bound.sin_port);
    } else if (out_bound_port) {
        *out_bound_port = port;
    }
    return s;
}

static void spawn_worker(
#ifdef _WIN32
    LPTHREAD_START_ROUTINE fn,
#else
    void *(*fn)(void *),
#endif
    cloverd_sock_t client_fd
) {
    client_ctx_t *ctx = (client_ctx_t *)malloc(sizeof(*ctx));
    if (!ctx) {
        cloverd_close_sock(client_fd);
        return;
    }
    ctx->fd = client_fd;
#ifdef _WIN32
    HANDLE h = CreateThread(NULL, 0, fn, ctx, 0, NULL);
    if (!h) {
        free(ctx);
        cloverd_close_sock(client_fd);
    } else {
        CloseHandle(h);
    }
#else
    pthread_t th;
    pthread_attr_t attr;
    pthread_attr_init(&attr);
    pthread_attr_setdetachstate(&attr, PTHREAD_CREATE_DETACHED);
    if (pthread_create(&th, &attr, fn, ctx) != 0) {
        free(ctx);
        cloverd_close_sock(client_fd);
    }
    pthread_attr_destroy(&attr);
#endif
}

#ifdef _WIN32
static DWORD WINAPI http_accept_loop(LPVOID arg)
#else
static void *http_accept_loop(void *arg)
#endif
{
    (void)arg;
    while (g_srv.running && g_srv.http_listen_fd != CLOVERD_INVALID_SOCK) {
        cloverd_sock_t cfd = accept(g_srv.http_listen_fd, NULL, NULL);
        if (cfd == CLOVERD_INVALID_SOCK) {
            if (!g_srv.running) break;
            continue;
        }
        spawn_worker(http_client_thread, cfd);
    }
#ifdef _WIN32
    return 0;
#else
    return NULL;
#endif
}

/* ============================================================================================
 * Engine & Optional PTX Shared-Library Loading + CLI Entrypoint
 * ============================================================================================ */

static void init_mock_tile(void) {
    uint64_t st = 0x517CC1B727220A95ULL;
    for (int i = 0; i < 1024; i++) {
        g_srv.mock_tile[i] = (uint8_t)(splitmix64_next(&st) & 0xFFu);
    }
    for (int r = 0; r < 16; r++) {
        g_srv.mock_scales[r] = 0x3C00u; /* 1.0 in IEEE FP16 */
    }
}

static void try_load_ptx_plugin(void) {
    const char *candidates[] = {
        g_srv.ptx_so_path[0] ? g_srv.ptx_so_path : NULL,
        "./libcloverd_ptx.so",
        "src/cloverd/libcloverd_ptx.so",
        NULL
    };
    for (int i = 0; i < 4; i++) {
        if (!candidates[i]) continue;
        void *dl = cloverd_dlopen(candidates[i]);
        if (dl) {
            g_srv.ptx_dl        = dl;
            g_srv.fn_ptx_alloc  = (cloverd_ptx_alloc_mapped_fn)cloverd_dlsym(dl, "cloverd_ptx_alloc_mapped_ring");
            g_srv.fn_ptx_free   = (cloverd_ptx_free_mapped_fn)cloverd_dlsym(dl, "cloverd_ptx_free_mapped_ring");
            g_srv.fn_ptx_vram   = (cloverd_ptx_vram_info_fn)cloverd_dlsym(dl, "cloverd_ptx_vram_info");
            g_srv.fn_ptx_sample = (cloverd_ptx_sample_to_ring_fn)cloverd_dlsym(dl, "cloverd_ptx_sample_logits_to_ring");
            return;
        }
    }
}

static int load_qwen4_engine(void) {
    const char *candidates[] = {
        g_srv.engine_so_path[0] ? g_srv.engine_so_path : NULL,
        "./libqwen4_35b_hg4.so",
        "./libqwen4_35b_hg4_engine.so",
        "../models/qwen4-35b-a3b/libqwen4_35b_hg4.so",
        "../models/qwen4-35b-a3b/libqwen4_35b_hg4_engine.so",
        "src/models/qwen4-35b-a3b/libqwen4_35b_hg4_engine.so"
    };
    void *dl = NULL;
    for (size_t i = 0; i < sizeof(candidates) / sizeof(candidates[0]); i++) {
        if (!candidates[i]) continue;
        dl = cloverd_dlopen(candidates[i]);
        if (dl) break;
    }
    if (!dl) {
        fprintf(stderr, "[cloverd] Failed to dlopen libqwen4_35b_hg4.so (pass --engine-so or --mock-engine)\n");
        return -1;
    }
    g_srv.engine_dl      = dl;
    g_srv.fn_init        = (qwen4_hg4_init_fn)cloverd_dlsym(dl, "qwen4_hg4_init");
    g_srv.fn_reset       = (qwen4_hg4_cache_reset_fn)cloverd_dlsym(dl, "qwen4_hg4_cache_reset");
    g_srv.fn_is_gpu      = (qwen4_hg4_is_gpu_resident_fn)cloverd_dlsym(dl, "qwen4_hg4_is_gpu_resident");
    g_srv.fn_feed        = (qwen4_hg4_cache_feed_fn)cloverd_dlsym(dl, "qwen4_hg4_cache_feed");
    g_srv.fn_feed_argmax = (qwen4_hg4_cache_feed_argmax_fn)cloverd_dlsym(dl, "qwen4_hg4_cache_feed_argmax");
    g_srv.fn_feed_sample = (qwen4_hg4_cache_feed_sample_fn)cloverd_dlsym(dl, "qwen4_hg4_cache_feed_sample");
    g_srv.fn_has_mtp     = (qwen4_hg4_has_mtp_fn)cloverd_dlsym(dl, "qwen4_hg4_has_mtp");
    g_srv.fn_decode_mtp  = (qwen4_hg4_decode_step_mtp_fn)cloverd_dlsym(dl, "qwen4_hg4_decode_step_mtp");
    g_srv.fn_rollback_mtp = (qwen4_hg4_rollback_mtp_bonus_fn)cloverd_dlsym(dl, "qwen4_hg4_rollback_mtp_bonus");
    g_srv.fn_feed_mixed  = (qwen4_hg4_cache_feed_mixed_embeds_fn)cloverd_dlsym(dl, "qwen4_hg4_cache_feed_mixed_embeds");

    if (!g_srv.fn_init || !g_srv.fn_reset || !g_srv.fn_feed) {
        fprintf(stderr, "[cloverd] Missing required qwen4_hg4_* symbols in shared library\n");
        return -2;
    }
    if (!g_srv.model_dir[0]) {
        const char *env_dir = getenv("CLOVER_QWEN4_HG4_DIR");
        if (env_dir && env_dir[0]) {
            snprintf(g_srv.model_dir, sizeof(g_srv.model_dir), "%s", env_dir);
        } else {
            fprintf(stderr, "[cloverd] Missing --model-dir <hg4_dir> (or CLOVER_QWEN4_HG4_DIR)\n");
            return -3;
        }
    }
    int rc = g_srv.fn_init(g_srv.model_dir);
    if (rc != 0) {
        fprintf(stderr, "[cloverd] qwen4_hg4_init('%s') failed with rc=%d\n", g_srv.model_dir, rc);
        return rc;
    }
    g_srv.engine_ready = 1;
    return 0;
}

static void print_usage(const char *prog) {
    printf(
        "Usage: %s [options]\n"
        "  --host <ip>            Bind address (default: 127.0.0.1)\n"
        "  --tsock-port <port>    Binary CLTS token socket port (default: 8789, 0 = ephemeral)\n"
        "  --http-port <port>     HTTP /health, /metrics, /v1/models port (default: 8791, 0 = ephemeral)\n"
        "  --model-dir <dir>      Path to Qwen4-35B-A3B HG4 weight directory\n"
        "  --engine-so <path>     Path to libqwen4_35b_hg4.so\n"
        "  --ptx-so <path>        Path to libcloverd_ptx.so\n"
        "  --model-id <id>        Model identifier exposed on /v1/models (default: qwen4-35b-a3b-hg4)\n"
        "  --mock-engine          Use deterministic built-in AVX/HG4 mock engine (zero external weights)\n"
        "  --mock-step-us <us>    Synthetic per-token sleep in mock mode (default: 0)\n"
        "  --port-file <path>     Write '<tsock_port> <http_port>\\n' once sockets are bound\n"
        "  --help                 Show this help message\n",
        prog
    );
}

int main(int argc, char **argv) {
    memset(&g_srv, 0, sizeof(g_srv));
    g_srv.running         = 1;
    g_srv.tsock_port      = CLOVERD_DEFAULT_TSOCK_PORT;
    g_srv.http_port       = CLOVERD_DEFAULT_HTTP_PORT;
    g_srv.tsock_listen_fd = CLOVERD_INVALID_SOCK;
    g_srv.http_listen_fd  = CLOVERD_INVALID_SOCK;
    g_srv.start_time_ms   = cloverd_now_ms();
    snprintf(g_srv.bind_host, sizeof(g_srv.bind_host), "127.0.0.1");
    snprintf(g_srv.model_id, sizeof(g_srv.model_id), "qwen4-35b-a3b-hg4");

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--host") == 0 && i + 1 < argc) {
            snprintf(g_srv.bind_host, sizeof(g_srv.bind_host), "%s", argv[++i]);
        } else if (strcmp(argv[i], "--tsock-port") == 0 && i + 1 < argc) {
            g_srv.tsock_port = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--http-port") == 0 && i + 1 < argc) {
            g_srv.http_port = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--model-dir") == 0 && i + 1 < argc) {
            snprintf(g_srv.model_dir, sizeof(g_srv.model_dir), "%s", argv[++i]);
        } else if (strcmp(argv[i], "--engine-so") == 0 && i + 1 < argc) {
            snprintf(g_srv.engine_so_path, sizeof(g_srv.engine_so_path), "%s", argv[++i]);
        } else if (strcmp(argv[i], "--ptx-so") == 0 && i + 1 < argc) {
            snprintf(g_srv.ptx_so_path, sizeof(g_srv.ptx_so_path), "%s", argv[++i]);
        } else if (strcmp(argv[i], "--model-id") == 0 && i + 1 < argc) {
            snprintf(g_srv.model_id, sizeof(g_srv.model_id), "%s", argv[++i]);
        } else if (strcmp(argv[i], "--mock-engine") == 0) {
            g_srv.mock_engine = 1;
        } else if (strcmp(argv[i], "--mock-step-us") == 0 && i + 1 < argc) {
            g_srv.mock_step_us = (uint32_t)atoi(argv[++i]);
        } else if (strcmp(argv[i], "--port-file") == 0 && i + 1 < argc) {
            snprintf(g_srv.port_file, sizeof(g_srv.port_file), "%s", argv[++i]);
        } else if (strcmp(argv[i], "--help") == 0 || strcmp(argv[i], "-h") == 0) {
            print_usage(argv[0]);
            return 0;
        } else {
            fprintf(stderr, "[cloverd] Unknown argument: %s\n", argv[i]);
            print_usage(argv[0]);
            return 2;
        }
    }

#ifdef _WIN32
    WSADATA wsa;
    if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) {
        fprintf(stderr, "[cloverd] WSAStartup failed\n");
        return 1;
    }
#else
    signal(SIGPIPE, SIG_IGN);
#endif
    signal(SIGINT, cloverd_sig_handler);
    signal(SIGTERM, cloverd_sig_handler);

    cloverd_mutex_init(&g_srv.engine_mu);
    cloverd_mutex_init(&g_srv.stats_mu);
    init_mock_tile();
    try_load_ptx_plugin();

    if (cloverd_ring_init(&g_srv.ring, g_srv.fn_ptx_alloc, g_srv.fn_ptx_free) != 0) {
        fprintf(stderr, "[cloverd] Failed to allocate %u-byte SPSC ring\n",
                (unsigned int)CLOVERD_PINNED_RING_BYTES);
        return 1;
    }

    if (!g_srv.mock_engine) {
        if (load_qwen4_engine() != 0) {
            cloverd_ring_destroy(&g_srv.ring);
            return 1;
        }
    }

    g_srv.tsock_listen_fd = create_listen_socket(g_srv.bind_host, g_srv.tsock_port, &g_srv.bound_tsock_port);
    if (g_srv.tsock_listen_fd == CLOVERD_INVALID_SOCK) {
        fprintf(stderr, "[cloverd] Failed to bind tsock port %d on %s\n", g_srv.tsock_port, g_srv.bind_host);
        cloverd_ring_destroy(&g_srv.ring);
        return 1;
    }

    g_srv.http_listen_fd = create_listen_socket(g_srv.bind_host, g_srv.http_port, &g_srv.bound_http_port);
    if (g_srv.http_listen_fd == CLOVERD_INVALID_SOCK) {
        fprintf(stderr, "[cloverd] Failed to bind http port %d on %s\n", g_srv.http_port, g_srv.bind_host);
        cloverd_close_sock(g_srv.tsock_listen_fd);
        cloverd_ring_destroy(&g_srv.ring);
        return 1;
    }

    if (g_srv.port_file[0]) {
        FILE *pf = fopen(g_srv.port_file, "w");
        if (pf) {
            fprintf(pf, "%d %d\n", g_srv.bound_tsock_port, g_srv.bound_http_port);
            fclose(pf);
        }
    }

    fprintf(
        stdout,
        "[cloverd] Ready | mode=%s | ring=%s (%u B) | tsock://%s:%d | http://%s:%d\n",
        g_srv.mock_engine ? "mock" : "qwen4_hg4",
        cloverd_ring_mode_name(g_srv.ring.alloc_mode),
        (unsigned int)CLOVERD_PINNED_RING_BYTES,
        g_srv.bind_host, g_srv.bound_tsock_port,
        g_srv.bind_host, g_srv.bound_http_port
    );
    fflush(stdout);

#ifdef _WIN32
    HANDLE http_th = CreateThread(NULL, 0, http_accept_loop, NULL, 0, NULL);
#else
    pthread_t http_th;
    pthread_create(&http_th, NULL, http_accept_loop, NULL);
#endif

    while (g_srv.running && g_srv.tsock_listen_fd != CLOVERD_INVALID_SOCK) {
        cloverd_sock_t cfd = accept(g_srv.tsock_listen_fd, NULL, NULL);
        if (cfd == CLOVERD_INVALID_SOCK) {
            if (!g_srv.running) break;
            continue;
        }
        spawn_worker(tsock_client_thread, cfd);
    }

#ifdef _WIN32
    if (http_th) {
        WaitForSingleObject(http_th, 1000);
        CloseHandle(http_th);
    }
    WSACleanup();
#else
    pthread_join(http_th, NULL);
#endif

    cloverd_ring_destroy(&g_srv.ring);
    return 0;
}
