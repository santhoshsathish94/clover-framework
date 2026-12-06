/*
 * cloverd_ring.h — Zero-Copy `cudaHostAllocMapped` Lock-Free SPSC Token Ring
 * (`clover-ai-system/src/cloverd/cloverd_ring.h`)
 *
 * Allocates exactly `CLOVERD_PINNED_RING_BYTES` (64 KiB) of page-locked, GPU-mapped host RAM
 * via `cudaHostAllocMapped` when CUDA is available (compile-time or via `libcloverd_ptx.so`),
 * falling back gracefully to `posix_memalign` (+ best-effort `mlock` respecting `ulimit -l`)
 * on POSIX or `_aligned_malloc` on Windows.
 *
 * Memory layout inside the 64 KiB region (`CLOVERD_PINNED_RING_BYTES = 65536`):
 *   - `[0x0000 .. 0x003F]` (64 B): Producer cache line (`write_idx`, `gpu_sampled_tok`, `gpu_sample_seq`, `stop_flag`)
 *   - `[0x0040 .. 0x007F]` (64 B): Consumer cache line (`read_idx`, `active_req_id`, `dropped_count`)
 *   - `[0x0080 .. 0x7FFF]` (32,640 B): Zero-copy prompt / metadata staging arena (`8,160` int32 IDs)
 *   - `[0x8000 .. 0xFFFF]` (32,768 B): Power-of-two lock-free SPSC outbound token ring (`8,192` `int32_t` frames)
 */
#ifndef CLOVERD_RING_H
#define CLOVERD_RING_H

#if !defined(_WIN32) && !defined(_GNU_SOURCE) && (!defined(_POSIX_C_SOURCE) || _POSIX_C_SOURCE < 200112L)
#define _POSIX_C_SOURCE 200809L
#endif

#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <malloc.h>
#else
#include <sys/mman.h>
#include <unistd.h>
#endif

#ifdef CLOVERD_USE_CUDA_RUNTIME
#include <cuda_runtime.h>
#endif

#include "cloverd.h"

#ifdef __cplusplus
extern "C" {
#endif

#define CLOVERD_PINNED_RING_BYTES 65536u
#define CLOVERD_RING_TOKEN_CAP    8192u
#define CLOVERD_RING_TOKEN_MASK   (CLOVERD_RING_TOKEN_CAP - 1u)
#define CLOVERD_STAGING_CAP_IDS   8160u

enum cloverd_ring_alloc_mode_e {
    CLOVERD_RING_ALLOC_ALIGNED     = 0, /* posix_memalign / _aligned_malloc (no mlock / ulimit -l cap) */
    CLOVERD_RING_ALLOC_MLOCKED     = 1, /* posix_memalign + mlock page-locked host RAM */
    CLOVERD_RING_ALLOC_CUDA_MAPPED = 2  /* cudaHostAllocMapped zero-copy UVA / PCIe BAR mapped */
};

/* Cache-line isolated producer state (64 bytes) */
typedef struct {
    volatile uint32_t write_idx;       /* Monotonic SPSC write cursor */
    volatile int32_t  gpu_sampled_tok; /* Single 4B token slot written directly by GPU PTX kernel! */
    volatile uint32_t gpu_sample_seq;  /* Monotonic sequence written after __threadfence_system() */
    volatile uint32_t stop_flag;       /* Set by OP_STOP to abort decode immediately */
    uint8_t           pad0[48];
} cloverd_ring_prod_line_t;

/* Cache-line isolated consumer state (64 bytes) */
typedef struct {
    volatile uint32_t read_idx;        /* Monotonic SPSC read cursor */
    volatile uint32_t active_req_id;   /* Currently executing request ID (0 = idle) */
    volatile uint32_t total_pushed;    /* Diagnostic counter */
    volatile uint32_t reserved;
    uint8_t           pad1[48];
} cloverd_ring_cons_line_t;

/* Exact 65,536-byte mapped layout */
typedef struct {
    cloverd_ring_prod_line_t prod;                         /* 64 B */
    cloverd_ring_cons_line_t cons;                         /* 64 B */
    int32_t                  staging[CLOVERD_STAGING_CAP_IDS]; /* 32,640 B */
    int32_t                  tokens[CLOVERD_RING_TOKEN_CAP];   /* 32,768 B */
} cloverd_ring_region_t;

#if defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(sizeof(cloverd_ring_prod_line_t) == 64, "Producer cache line must be 64 bytes");
_Static_assert(sizeof(cloverd_ring_cons_line_t) == 64, "Consumer cache line must be 64 bytes");
_Static_assert(sizeof(cloverd_ring_region_t) == CLOVERD_PINNED_RING_BYTES,
               "cloverd_ring_region_t must match CLOVERD_PINNED_RING_BYTES (65536)");
#endif

typedef struct {
    cloverd_ring_region_t        *host_region;
    cloverd_ring_region_t        *dev_region; /* Non-NULL when mapped into CUDA UVA */
    size_t                        bytes;
    int                           alloc_mode; /* enum cloverd_ring_alloc_mode_e */
    cloverd_ptx_free_mapped_fn    ptx_free_fn;
} cloverd_ring_t;

/* Portable acquire/release helpers for C11 GCC/Clang and MSVC */
static inline uint32_t cloverd_atomic_load_u32_acq(const volatile uint32_t *p) {
#if defined(_MSC_VER)
    uint32_t v = *p;
    MemoryBarrier();
    return v;
#else
    return __atomic_load_n(p, __ATOMIC_ACQUIRE);
#endif
}

static inline void cloverd_atomic_store_u32_rel(volatile uint32_t *p, uint32_t v) {
#if defined(_MSC_VER)
    MemoryBarrier();
    *p = v;
#else
    __atomic_store_n(p, v, __ATOMIC_RELEASE);
#endif
}

static inline int32_t cloverd_atomic_load_i32_acq(const volatile int32_t *p) {
#if defined(_MSC_VER)
    int32_t v = *p;
    MemoryBarrier();
    return v;
#else
    return __atomic_load_n(p, __ATOMIC_ACQUIRE);
#endif
}

static inline void cloverd_atomic_store_i32_rel(volatile int32_t *p, int32_t v) {
#if defined(_MSC_VER)
    MemoryBarrier();
    *p = v;
#else
    __atomic_store_n(p, v, __ATOMIC_RELEASE);
#endif
}

static inline const char *cloverd_ring_mode_name(int mode) {
    switch (mode) {
        case CLOVERD_RING_ALLOC_CUDA_MAPPED: return "cudaHostAllocMapped";
        case CLOVERD_RING_ALLOC_MLOCKED:     return "posix_memalign+mlock";
        default:                             return "aligned_fallback";
    }
}

/*
 * Initialize the 64 KiB pinned zero-copy SPSC ring.
 * Tries:
 *   1. Dynamic `ptx_alloc_fn` (`cudaHostAllocMapped` from `libcloverd_ptx.so`) if provided
 *   2. Direct `cudaHostAlloc(..., cudaHostAllocMapped | cudaHostAllocPortable)` if `CLOVERD_USE_CUDA_RUNTIME`
 *   3. `posix_memalign(4096, 65536)` (+ optional `mlock`, gracefully ignoring `ulimit -l` cap) or `_aligned_malloc`
 */
static inline int cloverd_ring_init(
    cloverd_ring_t *ring,
    cloverd_ptx_alloc_mapped_fn ptx_alloc_fn,
    cloverd_ptx_free_mapped_fn ptx_free_fn
) {
    if (!ring) return -1;
    memset(ring, 0, sizeof(*ring));
    ring->bytes = CLOVERD_PINNED_RING_BYTES;

    if (ptx_alloc_fn != NULL) {
        void *h_ptr = NULL;
        void *d_ptr = NULL;
        if (ptx_alloc_fn(CLOVERD_PINNED_RING_BYTES, &h_ptr, &d_ptr) == 0 && h_ptr != NULL) {
            ring->host_region = (cloverd_ring_region_t *)h_ptr;
            ring->dev_region  = (cloverd_ring_region_t *)d_ptr;
            ring->alloc_mode  = CLOVERD_RING_ALLOC_CUDA_MAPPED;
            ring->ptx_free_fn = ptx_free_fn;
            memset(ring->host_region, 0, CLOVERD_PINNED_RING_BYTES);
            return 0;
        }
    }

#ifdef CLOVERD_USE_CUDA_RUNTIME
    {
        void *h_ptr = NULL;
        void *d_ptr = NULL;
        if (cudaHostAlloc(&h_ptr, CLOVERD_PINNED_RING_BYTES,
                          cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess &&
            cudaHostGetDevicePointer(&d_ptr, h_ptr, 0) == cudaSuccess) {
            ring->host_region = (cloverd_ring_region_t *)h_ptr;
            ring->dev_region  = (cloverd_ring_region_t *)d_ptr;
            ring->alloc_mode  = CLOVERD_RING_ALLOC_CUDA_MAPPED;
            memset(ring->host_region, 0, CLOVERD_PINNED_RING_BYTES);
            return 0;
        }
        if (h_ptr != NULL) {
            cudaFreeHost(h_ptr);
        }
    }
#endif

#ifdef _WIN32
    {
        void *p = _aligned_malloc(CLOVERD_PINNED_RING_BYTES, 4096u);
        if (!p) return -1;
        memset(p, 0, CLOVERD_PINNED_RING_BYTES);
        ring->host_region = (cloverd_ring_region_t *)p;
        ring->dev_region  = NULL;
        ring->alloc_mode  = VirtualLock(p, CLOVERD_PINNED_RING_BYTES)
                                ? CLOVERD_RING_ALLOC_MLOCKED
                                : CLOVERD_RING_ALLOC_ALIGNED;
        return 0;
    }
#else
    {
        void *p = NULL;
        if (posix_memalign(&p, 4096u, CLOVERD_PINNED_RING_BYTES) != 0 || !p) {
            return -1;
        }
        memset(p, 0, CLOVERD_PINNED_RING_BYTES);
        ring->host_region = (cloverd_ring_region_t *)p;
        ring->dev_region  = NULL;
        /* Respect low `ulimit -l` caps in unprivileged containers without failing! */
        if (mlock(p, CLOVERD_PINNED_RING_BYTES) == 0) {
            ring->alloc_mode = CLOVERD_RING_ALLOC_MLOCKED;
        } else {
            ring->alloc_mode = CLOVERD_RING_ALLOC_ALIGNED;
        }
        return 0;
    }
#endif
}

static inline void cloverd_ring_destroy(cloverd_ring_t *ring) {
    if (!ring || !ring->host_region) return;
    if (ring->alloc_mode == CLOVERD_RING_ALLOC_CUDA_MAPPED) {
        if (ring->ptx_free_fn) {
            ring->ptx_free_fn(ring->host_region);
        }
#ifdef CLOVERD_USE_CUDA_RUNTIME
        else {
            cudaFreeHost(ring->host_region);
        }
#endif
    } else {
#ifdef _WIN32
        if (ring->alloc_mode == CLOVERD_RING_ALLOC_MLOCKED) {
            VirtualUnlock(ring->host_region, ring->bytes);
        }
        _aligned_free(ring->host_region);
#else
        if (ring->alloc_mode == CLOVERD_RING_ALLOC_MLOCKED) {
            munlock(ring->host_region, ring->bytes);
        }
        free(ring->host_region);
#endif
    }
    memset(ring, 0, sizeof(*ring));
}

static inline void cloverd_ring_reset(cloverd_ring_t *ring, uint32_t req_id) {
    if (!ring || !ring->host_region) return;
    cloverd_atomic_store_u32_rel(&ring->host_region->prod.stop_flag, 0u);
    cloverd_atomic_store_u32_rel(&ring->host_region->prod.write_idx, 0u);
    cloverd_atomic_store_u32_rel(&ring->host_region->cons.read_idx, 0u);
    cloverd_atomic_store_u32_rel(&ring->host_region->cons.active_req_id, req_id);
}

static inline uint32_t cloverd_ring_count(const cloverd_ring_t *ring) {
    uint32_t w = cloverd_atomic_load_u32_acq(&ring->host_region->prod.write_idx);
    uint32_t r = cloverd_atomic_load_u32_acq(&ring->host_region->cons.read_idx);
    return w - r;
}

/* Lock-free SPSC push of a single 4-byte token ID. Returns 1 on success, 0 if full. */
static inline int cloverd_ring_push(cloverd_ring_t *ring, int32_t token_id) {
    cloverd_ring_region_t *reg = ring->host_region;
    uint32_t w = reg->prod.write_idx;
    uint32_t r = cloverd_atomic_load_u32_acq(&reg->cons.read_idx);
    if ((w - r) >= CLOVERD_RING_TOKEN_CAP) {
        return 0;
    }
    reg->tokens[w & CLOVERD_RING_TOKEN_MASK] = token_id;
    reg->cons.total_pushed++;
    cloverd_atomic_store_u32_rel(&reg->prod.write_idx, w + 1u);
    return 1;
}

/* Lock-free SPSC pop of a single 4-byte token ID. Returns 1 on success, 0 if empty. */
static inline int cloverd_ring_pop(cloverd_ring_t *ring, int32_t *out_token_id) {
    cloverd_ring_region_t *reg = ring->host_region;
    uint32_t r = reg->cons.read_idx;
    uint32_t w = cloverd_atomic_load_u32_acq(&reg->prod.write_idx);
    if (r == w) {
        return 0;
    }
    *out_token_id = reg->tokens[r & CLOVERD_RING_TOKEN_MASK];
    cloverd_atomic_store_u32_rel(&reg->cons.read_idx, r + 1u);
    return 1;
}

/* Device-side pointer to the single 4-byte `gpu_sampled_tok` host slot (`NULL` if not CUDA-mapped). */
static inline int32_t *cloverd_ring_dev_token_slot(cloverd_ring_t *ring) {
    if (!ring || !ring->dev_region) return NULL;
    return (int32_t *)&ring->dev_region->prod.gpu_sampled_tok;
}

static inline uint32_t *cloverd_ring_dev_seq_slot(cloverd_ring_t *ring) {
    if (!ring || !ring->dev_region) return NULL;
    return (uint32_t *)&ring->dev_region->prod.gpu_sample_seq;
}

#ifdef __cplusplus
}
#endif

#endif /* CLOVERD_RING_H */
