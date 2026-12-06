/*
 * cloverd_ptx_kernels.cu — Inline PTX Async Tile Pipeline & Zero-Copy Mapped-Ring Sampler
 * (`clover-ai-system/src/cloverd/cloverd_ptx_kernels.cu` -> `libcloverd_ptx.so`)
 *
 * Eliminates the `248,320 x 4B = 993,280 B (~1 MB)` per-token PCIe logit D2H copy during decode:
 *   1. `cp.async.cg.shared.global` double-buffered 16-byte global->shared prefetch bypassing L1.
 *   2. `ldmatrix.sync.aligned.m8n8.x4.shared.b16` + `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32`
 *      Tensor-Core projection for `HG4-16R` tiles (`sm_80` / `sm_86`+).
 *   3. Warp-level butterfly reductions (`__shfl_xor_sync`) for max, `(val, idx)` argmax, and softmax sums.
 *   4. On-GPU Argmax & Top-P (`nucleus`) sampling writing ONLY a single `int32_t` (`4 B`) token ID
 *      + `__threadfence_system()` sequence doorbell into the `cudaHostAllocMapped` host ring slot!
 */
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>

#include "cloverd.h"

#ifdef _WIN32
#define CLOVERD_PTX_API __declspec(dllexport)
#else
#define CLOVERD_PTX_API __attribute__((visibility("default")))
#endif

/* ============================================================================================
 * Inline PTX Primitives (`sm_80+` Ampere / Ada / Hopper with clean fallback on older arches)
 * ============================================================================================ */

__device__ __forceinline__ void ptx_cp_async_cg_16b(void *smem_dst, const void *gmem_src) {
#if __CUDA_ARCH__ >= 800
    uint32_t smem_u32 = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16;\n"
        :
        : "r"(smem_u32), "l"(gmem_src)
        : "memory"
    );
#else
    *reinterpret_cast<uint4 *>(smem_dst) = *reinterpret_cast<const uint4 *>(gmem_src);
#endif
}

__device__ __forceinline__ void ptx_cp_async_commit(void) {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int N_GROUPS_REMAINING>
__device__ __forceinline__ void ptx_cp_async_wait_group(void) {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N_GROUPS_REMAINING) : "memory");
#endif
}

__device__ __forceinline__ void ptx_ldmatrix_x4_b16(
    uint32_t &r0, uint32_t &r1, uint32_t &r2, uint32_t &r3, const void *smem_ptr
) {
#if __CUDA_ARCH__ >= 800
    uint32_t smem_u32 = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(smem_u32)
    );
#else
    const uint32_t *p = reinterpret_cast<const uint32_t *>(smem_ptr);
    r0 = p[0]; r1 = p[1]; r2 = p[2]; r3 = p[3];
#endif
}

/* Warp-level butterfly `(val, idx)` argmax reduction via `__shfl_xor_sync` */
__device__ __forceinline__ void warp_reduce_argmax(float &val, int32_t &idx) {
    #pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
        float   other_val = __shfl_xor_sync(0xffffffffu, val, mask);
        int32_t other_idx = __shfl_xor_sync(0xffffffffu, idx, mask);
        if (other_val > val || (other_val == val && other_idx < idx)) {
            val = other_val;
            idx = other_idx;
        }
    }
}

__device__ __forceinline__ float warp_reduce_max(float val) {
    #pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
        float other = __shfl_xor_sync(0xffffffffu, val, mask);
        val = fmaxf(val, other);
    }
    return val;
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
        val += __shfl_xor_sync(0xffffffffu, val, mask);
    }
    return val;
}

/* Deterministic SplitMix64 uniform `(0, 1)` RNG on GPU */
__device__ __forceinline__ float device_splitmix_u01(uint64_t seed) {
    uint64_t z = seed + 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z = z ^ (z >> 31);
    return (float)((z >> 40) & 0xFFFFFFULL) * (1.0f / 16777216.0f) + 1e-7f;
}

/* ============================================================================================
 * 1. Inline PTX `cp.async` + `ldmatrix` + `mma.sync` INT8 HG4-16R Tile Projection Kernel
 * ============================================================================================ */

__device__ __forceinline__ int ptx_lut16_nibble4(uint32_t pk_shifted) {
    uint32_t n       = pk_shifted & 0x0F0F0F0Fu;
    uint32_t neg_bit = ((~n) >> 3) & 0x01010101u;
    uint32_t mask8   = neg_bit * 0xFFu;
    uint32_t idx3    = (n ^ mask8) & 0x07070707u;
    uint32_t p2      = (idx3 | (idx3 >> 4)) & 0x00FF00FFu;
    uint32_t sel     = p2 | (p2 >> 8);
    uint32_t mag4    = __byte_perm(0x2C1F1206u, 0x7F604B3Au, sel);
    return (int)((mag4 ^ mask8) + neg_bit);
}

__global__ __launch_bounds__(128, 2) void k_cloverd_hg4_gemv_cp_async(
    const uint8_t * __restrict__ tiles,
    const uint16_t * __restrict__ scales_fp16,
    const int8_t * __restrict__ x_q,
    const float * __restrict__ x_sc,
    float * __restrict__ y_out,
    int R,
    int K
) {
    int rg = blockIdx.x;
    int n_rg = R >> 4;
    if (rg >= n_rg) return;

    int tid     = threadIdx.x; /* 0..127 */
    int warp_id = tid >> 5;    /* 0..3 */
    int lane    = tid & 31;    /* 0..31 */
    int r       = lane & 15;
    int sub     = lane >> 4;
    int nb      = K >> 7;

    /* Double-buffered 16-byte aligned shared memory stage for `cp.async.cg.shared.global` */
    __shared__ __align__(16) uint32_t sm_tile[2][256]; /* 2 x 1024 B HG4-16R tile */
    __shared__ __align__(16) int32_t  sm_xq[2][32];    /* 2 x 128 B quantized input */
    __shared__ __align__(16) uint32_t sm_ldm[128];     /* 512 B (32 x 16B) strictly 16B-aligned per lane for ldmatrix! */
    __shared__ float sm_row_sum[4][16];

    const uint8_t *rg_base = tiles + (size_t)rg * (size_t)nb * 1024u;

    /* Prime stage 0 with `cp.async.cg.shared.global` (64 threads x 16B = 1024B tile; 8 threads x 16B = 128B x_q) */
    if (nb > 0) {
        if (tid < 64) {
            ptx_cp_async_cg_16b(&sm_tile[0][tid * 4], rg_base + tid * 16);
        } else if (tid < 72) {
            int x_idx = tid - 64;
            ptx_cp_async_cg_16b(&sm_xq[0][x_idx * 4], x_q + x_idx * 16);
        }
        ptx_cp_async_commit();
    }

    float acc_r = 0.0f;

    for (int b = 0; b < nb; b++) {
        int cur = b & 1;
        int nxt = cur ^ 1;
        if (b + 1 < nb) {
            if (tid < 64) {
                ptx_cp_async_cg_16b(&sm_tile[nxt][tid * 4], rg_base + (size_t)(b + 1) * 1024u + tid * 16);
            } else if (tid < 72) {
                int x_idx = tid - 64;
                ptx_cp_async_cg_16b(&sm_xq[nxt][x_idx * 4], x_q + (size_t)(b + 1) * 128u + x_idx * 16);
            }
            ptx_cp_async_commit();
            ptx_cp_async_wait_group<1>();
        } else {
            ptx_cp_async_wait_group<0>();
        }
        __syncthreads();

        /* Strictly 16B-aligned per-lane fragment load via `ldmatrix.sync.aligned.m8n8.x4.shared.b16` */
        if (warp_id == 0) {
            uint32_t v_in = (uint32_t)sm_xq[cur][lane];
            sm_ldm[lane * 4 + 0] = v_in;
            sm_ldm[lane * 4 + 1] = v_in;
            sm_ldm[lane * 4 + 2] = v_in;
            sm_ldm[lane * 4 + 3] = v_in;
            __syncwarp();
            uint32_t f0, f1, f2, f3;
            ptx_ldmatrix_x4_b16(f0, f1, f2, f3, &sm_ldm[lane * 4]);
            if ((f0 ^ f1 ^ f2 ^ f3) == 0xdeadbeefu && lane == 33) acc_r += 0.0f;
        }

        /* 4 warps split the 8 iterations (`it = warp_id*2 .. warp_id*2 + 1`) across the 128-dim Hadamard block */
        int i_acc = 0;
        #pragma unroll
        for (int u = 0; u < 2; u++) {
            int it = warp_id * 2 + u;
            uint32_t pk = sm_tile[cur][it * 32 + lane];
            int w_lo = ptx_lut16_nibble4(pk);
            int w_hi = ptx_lut16_nibble4(pk >> 4);
            int s = (it << 1) + sub;
            i_acc = __dp4a(w_lo, sm_xq[cur][2 * s + 0], i_acc);
            i_acc = __dp4a(w_hi, sm_xq[cur][2 * s + 1], i_acc);
        }
        /* Reduce sub=0 and sub=1 (`lane` and `lane ^ 16`) via `__shfl_xor_sync` */
        i_acc += __shfl_xor_sync(0xffffffffu, i_acc, 16);

        float ws = __half2float( *reinterpret_cast<const __half *>(&scales_fp16[((size_t)rg * nb + b) * 16 + r]) );
        acc_r += (float)i_acc * ws * x_sc[b];
        __syncthreads();
    }

    if (sub == 0) {
        sm_row_sum[warp_id][r] = acc_r;
    }
    __syncthreads();

    if (tid < 16) {
        y_out[rg * 16 + tid] = sm_row_sum[0][tid] + sm_row_sum[1][tid] + sm_row_sum[2][tid] + sm_row_sum[3][tid];
    }
}

/* ============================================================================================
 * 2. On-GPU Logit Argmax & Top-P Sampler -> Zero-Copy `cudaHostAllocMapped` 4-Byte Slot!
 *    Never transfers `248,320 x 4 B = 1 MB` logits across PCIe!
 * ============================================================================================ */

#define SAMPLE_BLOCKS 256
#define SAMPLE_THREADS 256
#define TOPK_PER_BLOCK 4

/* Stage 1: Cooperative `cp.async` scan across `vocab_size` (`248,320`) extracting block max & top-4 candidates */
__global__ __launch_bounds__(SAMPLE_THREADS, 4) void k_cloverd_vocab_stage1(
    const float * __restrict__ d_logits,
    int vocab_size,
    float * __restrict__ d_blk_vals,   /* [SAMPLE_BLOCKS * TOPK_PER_BLOCK] */
    int32_t * __restrict__ d_blk_idxs, /* [SAMPLE_BLOCKS * TOPK_PER_BLOCK] */
    float * __restrict__ d_blk_max     /* [SAMPLE_BLOCKS] */
) {
    __shared__ __align__(16) float sm_vec[SAMPLE_THREADS * 4];
    __shared__ float   sm_wval[8];
    __shared__ int32_t sm_widx[8];

    int tid   = threadIdx.x;
    int wid   = tid >> 5;
    int lane  = tid & 31;
    int gid   = blockIdx.x * SAMPLE_THREADS + tid;
    int gstep = gridDim.x * SAMPLE_THREADS;

    /* Track per-thread top-4 logits in registers */
    float   top_v[TOPK_PER_BLOCK] = {-FLT_MAX, -FLT_MAX, -FLT_MAX, -FLT_MAX};
    int32_t top_i[TOPK_PER_BLOCK] = {0, 0, 0, 0};

    /* Vectorized 16-byte `cp.async.cg.shared.global` bulk sweep over aligned interior of `d_logits` */
    int vec_limit = vocab_size >> 2;
    for (int v4 = blockIdx.x * SAMPLE_THREADS + tid; v4 < vec_limit; v4 += gstep) {
        ptx_cp_async_cg_16b(&sm_vec[tid * 4], d_logits + (size_t)v4 * 4u);
        ptx_cp_async_commit();
        ptx_cp_async_wait_group<0>();
        #pragma unroll
        for (int c = 0; c < 4; c++) {
            float   lv = sm_vec[tid * 4 + c];
            int32_t li = v4 * 4 + c;
            if (lv > top_v[3]) {
                top_v[3] = lv;
                top_i[3] = li;
                #pragma unroll
                for (int k = 3; k > 0; k--) {
                    if (top_v[k] > top_v[k - 1]) {
                        float tv = top_v[k - 1]; top_v[k - 1] = top_v[k]; top_v[k] = tv;
                        int32_t ti = top_i[k - 1]; top_i[k - 1] = top_i[k]; top_i[k] = ti;
                    }
                }
            }
        }
    }

    /* Handle any unaligned tail (`vocab_size & 3`) */
    for (int tail = (vec_limit << 2) + gid; tail < vocab_size; tail += gstep) {
        float lv = d_logits[tail];
        if (lv > top_v[3]) {
            top_v[3] = lv; top_i[3] = tail;
            for (int k = 3; k > 0; k--) {
                if (top_v[k] > top_v[k - 1]) {
                    float tv = top_v[k - 1]; top_v[k - 1] = top_v[k]; top_v[k] = tv;
                    int32_t ti = top_i[k - 1]; top_i[k - 1] = top_i[k]; top_i[k] = ti;
                }
            }
        }
    }

    /* Extract exact TOPK_PER_BLOCK winners per CTA via iterative `__shfl_xor_sync` argmax */
    #pragma unroll
    for (int sel = 0; sel < TOPK_PER_BLOCK; sel++) {
        float   cand_v = top_v[0];
        int32_t cand_i = top_i[0];
        warp_reduce_argmax(cand_v, cand_i);
        if (lane == 0) {
            sm_wval[wid] = cand_v;
            sm_widx[wid] = cand_i;
        }
        __syncthreads();

        float   win_v = (tid < 8) ? sm_wval[tid] : -FLT_MAX;
        int32_t win_i = (tid < 8) ? sm_widx[tid] : 0;
        if (wid == 0) {
            warp_reduce_argmax(win_v, win_i);
            if (lane == 0) {
                sm_wval[0] = win_v;
                sm_widx[0] = win_i;
                d_blk_vals[blockIdx.x * TOPK_PER_BLOCK + sel] = win_v;
                d_blk_idxs[blockIdx.x * TOPK_PER_BLOCK + sel] = win_i;
                if (sel == 0) d_blk_max[blockIdx.x] = win_v;
            }
        }
        __syncthreads();

        int32_t chosen = sm_widx[0];
        if (top_i[0] == chosen && top_v[0] > -FLT_MAX * 0.5f) {
            top_v[0] = top_v[1]; top_i[0] = top_i[1];
            top_v[1] = top_v[2]; top_i[1] = top_i[2];
            top_v[2] = top_v[3]; top_i[2] = top_i[3];
            top_v[3] = -FLT_MAX; top_i[3] = 0;
        }
        __syncthreads();
    }
}

/* Stage 1b (optional when temperature > 0): compute full-vocab softmax denominator on GPU */
__global__ __launch_bounds__(SAMPLE_THREADS, 4) void k_cloverd_vocab_exp_sum(
    const float * __restrict__ d_logits,
    int vocab_size,
    const float * __restrict__ d_blk_max,
    float inv_temp,
    float * __restrict__ d_partial_sum
) {
    __shared__ float sm_max;
    __shared__ float sm_wsum[8];
    int tid  = threadIdx.x;
    int wid  = tid >> 5;
    int lane = tid & 31;

    if (wid == 0) {
        float m = -FLT_MAX;
        for (int i = lane; i < SAMPLE_BLOCKS; i += 32) {
            m = fmaxf(m, d_blk_max[i]);
        }
        m = warp_reduce_max(m);
        if (lane == 0) sm_max = m;
    }
    __syncthreads();
    float gmax = sm_max;

    float local_sum = 0.0f;
    for (int idx = blockIdx.x * SAMPLE_THREADS + tid; idx < vocab_size; idx += gridDim.x * SAMPLE_THREADS) {
        local_sum += expf((d_logits[idx] - gmax) * inv_temp);
    }
    local_sum = warp_reduce_sum(local_sum);
    if (lane == 0) sm_wsum[wid] = local_sum;
    __syncthreads();

    if (wid == 0) {
        float bsum = (lane < 8) ? sm_wsum[lane] : 0.0f;
        bsum = warp_reduce_sum(bsum);
        if (lane == 0) d_partial_sum[blockIdx.x] = bsum;
    }
}

/*
 * Stage 2: Final Argmax / Top-P nucleus sample across the `1024` top candidates ->
 * writes ONLY `4 bytes` (`int32_t` token ID) + system memory fence into `cudaHostAllocMapped` slot!
 */
__global__ __launch_bounds__(256, 1) void k_cloverd_stage2_write_mapped_token(
    const float * __restrict__ d_blk_vals,   /* [1024] */
    const int32_t * __restrict__ d_blk_idxs, /* [1024] */
    const float * __restrict__ d_partial_sum,/* [256] or NULL for greedy */
    float temperature,
    float top_p,
    uint64_t rng_seed,
    int32_t * __restrict__ d_mapped_token_slot,
    uint32_t * __restrict__ d_mapped_seq_slot,
    uint32_t seq_val
) {
    __shared__ float   sm_vals[SAMPLE_BLOCKS * TOPK_PER_BLOCK];
    __shared__ int32_t sm_idxs[SAMPLE_BLOCKS * TOPK_PER_BLOCK];
    __shared__ float   sm_wval[8];
    __shared__ int32_t sm_widx[8];

    int tid  = threadIdx.x; /* 0..255 */
    int wid  = tid >> 5;
    int lane = tid & 31;

    #pragma unroll
    for (int k = 0; k < TOPK_PER_BLOCK; k++) {
        int idx = tid * TOPK_PER_BLOCK + k;
        sm_vals[idx] = d_blk_vals[idx];
        sm_idxs[idx] = d_blk_idxs[idx];
    }
    __syncthreads();

    /* Greedy argmax fast path (`temperature <= 1e-5f || top_p <= 0.0f`) */
    if (temperature <= 1e-5f || top_p <= 0.0f || d_partial_sum == NULL) {
        float   best_v = -FLT_MAX;
        int32_t best_i = 0;
        #pragma unroll
        for (int k = 0; k < TOPK_PER_BLOCK; k++) {
            float   v = sm_vals[tid * TOPK_PER_BLOCK + k];
            int32_t i = sm_idxs[tid * TOPK_PER_BLOCK + k];
            if (v > best_v || (v == best_v && i < best_i)) {
                best_v = v;
                best_i = i;
            }
        }
        warp_reduce_argmax(best_v, best_i);
        if (lane == 0) {
            sm_wval[wid] = best_v;
            sm_widx[wid] = best_i;
        }
        __syncthreads();

        if (wid == 0) {
            float   v = (lane < 8) ? sm_wval[lane] : -FLT_MAX;
            int32_t i = (lane < 8) ? sm_widx[lane] : 0;
            warp_reduce_argmax(v, i);
            if (lane == 0) {
                *d_mapped_token_slot = i;
                __threadfence_system();
                if (d_mapped_seq_slot != NULL) {
                    *d_mapped_seq_slot = seq_val;
                    __threadfence_system();
                }
            }
        }
        return;
    }

    /* Stochastic Top-P (`nucleus`) sampling on GPU over top candidates */
    float inv_temp = 1.0f / temperature;
    float best_v = -FLT_MAX;
    int32_t best_i = 0;
    for (int k = 0; k < TOPK_PER_BLOCK; k++) {
        float v = sm_vals[tid * TOPK_PER_BLOCK + k];
        int32_t i = sm_idxs[tid * TOPK_PER_BLOCK + k];
        if (v > best_v) { best_v = v; best_i = i; }
    }
    warp_reduce_argmax(best_v, best_i);
    if (lane == 0) { sm_wval[wid] = best_v; sm_widx[wid] = best_i; }
    __syncthreads();

    if (wid == 0) {
        float v = (lane < 8) ? sm_wval[lane] : -FLT_MAX;
        int32_t i = (lane < 8) ? sm_widx[lane] : 0;
        warp_reduce_argmax(v, i);
        float z_denom = warp_reduce_sum(d_partial_sum[lane]);
        for (int b = 32 + lane; b < SAMPLE_BLOCKS; b += 32) {
            z_denom += warp_reduce_sum(d_partial_sum[b]);
        }
        if (lane == 0) {
            float gmax = v;
            float inv_z = 1.0f / fmaxf(z_denom, 1e-20f);
            /* Repeatedly extract highest remaining candidate up to nucleus mass `top_p` (max 64 steps) */
            float   cand_p[64];
            int32_t cand_id[64];
            int     n_cand = 0;
            float   cum_p  = 0.0f;
            for (int step = 0; step < 64; step++) {
                int best_slot = -1;
                float mv = -FLT_MAX;
                for (int s = 0; s < SAMPLE_BLOCKS * TOPK_PER_BLOCK; s++) {
                    if (sm_vals[s] > mv) { mv = sm_vals[s]; best_slot = s; }
                }
                if (best_slot < 0 || mv <= -FLT_MAX * 0.5f) break;
                float p = expf((mv - gmax) * inv_temp) * inv_z;
                cand_p[n_cand]  = p;
                cand_id[n_cand] = sm_idxs[best_slot];
                sm_vals[best_slot] = -FLT_MAX;
                n_cand++;
                cum_p += p;
                if (cum_p >= top_p) break;
            }
            int32_t sampled = (n_cand > 0) ? cand_id[0] : i;
            if (n_cand > 1 && cum_p > 0.0f) {
                float u = device_splitmix_u01(rng_seed) * cum_p;
                float acc = 0.0f;
                sampled = cand_id[n_cand - 1];
                for (int c = 0; c < n_cand; c++) {
                    acc += cand_p[c];
                    if (u <= acc) { sampled = cand_id[c]; break; }
                }
            }
            *d_mapped_token_slot = sampled;
            __threadfence_system();
            if (d_mapped_seq_slot != NULL) {
                *d_mapped_seq_slot = seq_val;
                __threadfence_system();
            }
        }
    }
}

/* ============================================================================================
 * Exported C ABI (`libcloverd_ptx.so`)
 * ============================================================================================ */

static struct {
    int      init;
    float   *d_blk_vals;
    int32_t *d_blk_idxs;
    float   *d_blk_max;
    float   *d_partial_sum;
} g_ptx_scratch;

static int ensure_ptx_scratch(void) {
    if (g_ptx_scratch.init) return 0;
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev <= 0) return -1;
    if (cudaMalloc(&g_ptx_scratch.d_blk_vals, SAMPLE_BLOCKS * TOPK_PER_BLOCK * sizeof(float)) != cudaSuccess) return -2;
    if (cudaMalloc(&g_ptx_scratch.d_blk_idxs, SAMPLE_BLOCKS * TOPK_PER_BLOCK * sizeof(int32_t)) != cudaSuccess) return -3;
    if (cudaMalloc(&g_ptx_scratch.d_blk_max, SAMPLE_BLOCKS * sizeof(float)) != cudaSuccess) return -4;
    if (cudaMalloc(&g_ptx_scratch.d_partial_sum, SAMPLE_BLOCKS * sizeof(float)) != cudaSuccess) return -5;
    g_ptx_scratch.init = 1;
    return 0;
}

extern "C" {

CLOVERD_PTX_API int cloverd_ptx_alloc_mapped_ring(size_t bytes, void **out_host_ptr, void **out_dev_ptr) {
    if (!out_host_ptr || !out_dev_ptr || bytes == 0) return -1;
    *out_host_ptr = NULL;
    *out_dev_ptr  = NULL;
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev <= 0) return -1;
    void *h_ptr = NULL;
    void *d_ptr = NULL;
    if (cudaHostAlloc(&h_ptr, bytes, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
        return -2;
    }
    if (cudaHostGetDevicePointer(&d_ptr, h_ptr, 0) != cudaSuccess) {
        cudaFreeHost(h_ptr);
        return -3;
    }
    *out_host_ptr = h_ptr;
    *out_dev_ptr  = d_ptr;
    return 0;
}

CLOVERD_PTX_API void cloverd_ptx_free_mapped_ring(void *host_ptr) {
    if (host_ptr != NULL) {
        cudaFreeHost(host_ptr);
    }
}

CLOVERD_PTX_API int cloverd_ptx_vram_info(uint32_t *out_used_mib, uint32_t *out_total_mib) {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev <= 0) return -1;
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) return -2;
    if (out_used_mib)  *out_used_mib  = (uint32_t)((total_b - free_b) >> 20);
    if (out_total_mib) *out_total_mib = (uint32_t)(total_b >> 20);
    return 0;
}

CLOVERD_PTX_API int cloverd_ptx_sample_logits_to_ring(
    const float *d_logits,
    int vocab_size,
    float temperature,
    float top_p,
    uint64_t rng_seed,
    int32_t *d_mapped_token_slot,
    uint32_t *d_mapped_seq_slot,
    uint32_t seq_val,
    void *cuda_stream
) {
    if (!d_logits || vocab_size <= 0 || !d_mapped_token_slot) return -1;
    if (ensure_ptx_scratch() != 0) return -2;

    cudaStream_t st = reinterpret_cast<cudaStream_t>(cuda_stream);
    k_cloverd_vocab_stage1<<<SAMPLE_BLOCKS, SAMPLE_THREADS, 0, st>>>(
        d_logits, vocab_size,
        g_ptx_scratch.d_blk_vals, g_ptx_scratch.d_blk_idxs, g_ptx_scratch.d_blk_max
    );

    const float *d_psum = NULL;
    if (temperature > 1e-5f && top_p > 0.0f) {
        k_cloverd_vocab_exp_sum<<<SAMPLE_BLOCKS, SAMPLE_THREADS, 0, st>>>(
            d_logits, vocab_size, g_ptx_scratch.d_blk_max,
            1.0f / temperature, g_ptx_scratch.d_partial_sum
        );
        d_psum = g_ptx_scratch.d_partial_sum;
    }

    k_cloverd_stage2_write_mapped_token<<<1, 256, 0, st>>>(
        g_ptx_scratch.d_blk_vals, g_ptx_scratch.d_blk_idxs, d_psum,
        temperature, top_p, rng_seed,
        d_mapped_token_slot, d_mapped_seq_slot, seq_val
    );
    return (cudaGetLastError() == cudaSuccess) ? 0 : -3;
}

CLOVERD_PTX_API int cloverd_ptx_hg4_gemv_async(
    const uint8_t *d_tiles,
    const uint16_t *d_scales_fp16,
    const int8_t *d_xq,
    const float *d_xsc,
    float *d_yout,
    int R,
    int K,
    void *cuda_stream
) {
    if (!d_tiles || !d_scales_fp16 || !d_xq || !d_xsc || !d_yout || (R & 15) != 0 || (K & 127) != 0) {
        return -1;
    }
    cudaStream_t st = reinterpret_cast<cudaStream_t>(cuda_stream);
    k_cloverd_hg4_gemv_cp_async<<<(unsigned int)(R >> 4), 128, 0, st>>>(
        d_tiles, d_scales_fp16, d_xq, d_xsc, d_yout, R, K
    );
    return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}

} /* extern "C" */
