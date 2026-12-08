/*
 * Universal GPU (`NVIDIA CUDA` + `AMD ROCm / HIP`) Matrix-Multiply & MoE VRAM Cache Accelerator
 * (`libhg_cuda_accel.so`) for Clover's Native C11 `HG4-16R` / `HG8-16R` / `HG2-16R` Inference Engines.
 *
 * Compiles with `nvcc` on NVIDIA (`RTX 3090/4090/5090`, `A100`, `H100/H200`) AND with `hipcc` on AMD
 * (`Instinct MI250/MI300X`, `Radeon RX 7900 XTX` / RDNA3+), exposing the exact same C ABI via `hg_cuda_hook.h`!
 */
#ifdef __HIP_PLATFORM_AMD__
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#define cudaSuccess             hipSuccess
#define cudaError_t             hipError_t
#define cudaStream_t            hipStream_t
#define cudaMalloc              hipMalloc
#define cudaFree                hipFree
#define cudaMallocHost(p, sz)   hipHostMalloc((void **)(p), (sz), 0)
#define cudaHostAlloc(p, sz, f) hipHostMalloc((void **)(p), (sz), (f))
#define cudaHostAllocDefault    0
#define cudaFreeHost            hipHostFree
#define cudaMemset              hipMemset
#define cudaMemsetAsync         hipMemsetAsync
#define cudaMemcpy              hipMemcpy
#define cudaMemcpyAsync         hipMemcpyAsync
#define cudaMemcpyToSymbol(s, src, cnt) hipMemcpyToSymbol(HIP_SYMBOL(s), (src), (cnt))
#define cudaMemcpyHostToDevice  hipMemcpyHostToDevice
#define cudaMemcpyDeviceToHost  hipMemcpyDeviceToHost
#define cudaMemcpyDeviceToDevice hipMemcpyDeviceToDevice
#define cudaSetDevice           hipSetDevice
#define cudaGetDeviceCount      hipGetDeviceCount
#define cudaMemGetInfo          hipMemGetInfo
#define cudaStreamCreate        hipStreamCreate
#define cudaStreamSynchronize   hipStreamSynchronize
#define cudaDeviceSynchronize   hipDeviceSynchronize
#define cudaGetLastError        hipGetLastError
#define d_shfl_16(v, src)       __shfl((v), (src), 16)
#define d_shfl_xor_16(v)        __shfl_xor((v), 16, 32)
#define d_shfl_xor_f32(v, m)    __shfl_xor((v), (m), 32)
#define d_sync_subwarp()        __syncthreads()
__device__ __forceinline__ int d_dp4a(int a, int b, int c) {
#if defined(__GFX906__) || defined(__GFX908__) || defined(__GFX90A__) || defined(__GFX940__) || defined(__GFX941__) || defined(__GFX942__) || defined(__GFX1100__) || defined(__GFX1101__) || defined(__GFX1200__)
    return __builtin_amdgcn_sdot4(a, b, c, false);
#else
    const int8_t *pa = reinterpret_cast<const int8_t *>(&a);
    const int8_t *pb = reinterpret_cast<const int8_t *>(&b);
    return c + (int)pa[0] * (int)pb[0] + (int)pa[1] * (int)pb[1] + (int)pa[2] * (int)pb[2] + (int)pa[3] * (int)pb[3];
#endif
}
#else
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#define d_shfl_16(v, src)       __shfl_sync(0xffffffffu, (v), (src), 16)
#define d_shfl_xor_16(v)        __shfl_xor_sync(0xffffffffu, (v), 16)
#define d_shfl_xor_f32(v, m)    __shfl_xor_sync(0xffffffffu, (v), (m))
#define d_sync_subwarp()        __syncwarp(0xffffffffu)
#define d_dp4a(a, b, c)         __dp4a((a), (b), (c))
#endif
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

static void release_host_pages(const void *p, size_t len) {
    if (!p || len < 65536) return;
    /* Round strictly INWARD to full interior 4 KiB pages `[start, end)` inside `[p, p + len)`
     * so we NEVER zero glibc's `malloc_chunk` header before `p` or adjacent heap data after `p + len`! */
    uintptr_t start = ((uintptr_t)p + 4095u) & ~(uintptr_t)4095u;
    uintptr_t end   = ((uintptr_t)p + len) & ~(uintptr_t)4095u;
    if (end > start) {
        madvise((void *)start, end - start, MADV_DONTNEED);
    }
}

extern "C" {
int hg_cuda_try_matmul(
    const uint8_t *h_tiles, const uint16_t *h_scales,
    uint32_t R, uint32_t K, uint32_t bits,
    const int8_t *h_xq, const float *h_xsc,
    float *h_Y, int T, int act_mode
);

int hg_cuda_try_moe_pairs(
    const uint8_t *h_exp_base, uint32_t n_exp_total, size_t exp_stride,
    size_t up_tiles_off, size_t dn_blob_off,
    uint32_t R_up, uint32_t K_up, uint32_t R_dn, uint32_t K_dn,
    uint32_t bits, int act_mode, int bf16_dn_round,
    const int8_t *h_xq, const float *h_xsc, int T,
    const int *h_pair_tok, const int *h_pair_slot, const float *h_pair_w, int n_pairs,
    float *h_out_add /* [T * R_dn] accumulated onto existing h_out_add */
);
}

__constant__ int8_t c_lut16_acc[16];

__device__ __forceinline__ float d_fp16_f32(uint16_t h) {
    return __half2float(*reinterpret_cast<const __half *>(&h));
}

__device__ __forceinline__ float d_bf16_round(float f) {
    uint32_t u = __float_as_uint(f);
    u += 0x7FFFu + ((u >> 16) & 1u);
    u &= 0xFFFF0000u;
    return __uint_as_float(u);
}

__device__ __forceinline__ int d_lut16_lo(uint32_t pk, int my_lut_u8) {
#ifdef __HIP_PLATFORM_AMD__
    int b0 = d_shfl_16(my_lut_u8, (int)((pk >>  0) & 0x0Fu));
    int b1 = d_shfl_16(my_lut_u8, (int)((pk >>  8) & 0x0Fu));
    int b2 = d_shfl_16(my_lut_u8, (int)((pk >> 16) & 0x0Fu));
    int b3 = d_shfl_16(my_lut_u8, (int)((pk >> 24) & 0x0Fu));
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
#else
    (void)my_lut_u8;
    uint32_t n = pk & 0x0F0F0F0Fu;
    uint32_t neg_bit = ((~n) >> 3) & 0x01010101u;
    uint32_t mask8 = neg_bit * 0xFFu;
    uint32_t idx3 = (n ^ mask8) & 0x07070707u;
    uint32_t p2 = (idx3 | (idx3 >> 4)) & 0x00FF00FFu;
    uint32_t sel = p2 | (p2 >> 8);
    uint32_t mag4 = __byte_perm(0x2C1F1206u, 0x7F604B3Au, sel);
    return (int)((mag4 ^ mask8) + neg_bit);
#endif
}

__device__ __forceinline__ int d_lut16_hi(uint32_t pk, int my_lut_u8) {
#ifdef __HIP_PLATFORM_AMD__
    int b0 = d_shfl_16(my_lut_u8, (int)((pk >>  4) & 0x0Fu));
    int b1 = d_shfl_16(my_lut_u8, (int)((pk >> 12) & 0x0Fu));
    int b2 = d_shfl_16(my_lut_u8, (int)((pk >> 20) & 0x0Fu));
    int b3 = d_shfl_16(my_lut_u8, (int)((pk >> 28) & 0x0Fu));
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
#else
    return d_lut16_lo(pk >> 4, my_lut_u8);
#endif
}

__device__ __forceinline__ int d_lut4_crumb(uint32_t pk, int shift, int lut4_pk) {
#ifdef __HIP_PLATFORM_AMD__
    int i0 = (pk >> (shift +  0)) & 0x03u;
    int i1 = (pk >> (shift +  8)) & 0x03u;
    int i2 = (pk >> (shift + 16)) & 0x03u;
    int i3 = (pk >> (shift + 24)) & 0x03u;
    return ((lut4_pk >> (i0 * 8)) & 0xFF)
         | (((lut4_pk >> (i1 * 8)) & 0xFF) << 8)
         | (((lut4_pk >> (i2 * 8)) & 0xFF) << 16)
         | (((lut4_pk >> (i3 * 8)) & 0xFF) << 24);
#else
    uint32_t u = (pk >> shift) & 0x03030303u;
    uint32_t p2 = (u | (u >> 4)) & 0x00FF00FFu;
    uint32_t sel = p2 | (p2 >> 8);
    return (int)__byte_perm((uint32_t)lut4_pk, 0u, sel);
#endif
}

/*
 * `act_mode`:
 *   0 = FP32 linear
 *   1 = SwiGLU  (out_R = R/2)
 *   2 = SiTU-GLU (out_R = R/2)
 *   3 = BF16-rounded ReLU^2 (Nemotron)
 *   4 = BF16-rounded linear (Nemotron)
 */
__global__ void k_hg_accel_16r(
    const uint8_t * __restrict__ tiles,
    const uint16_t * __restrict__ scales_fp16,
    int R, int K, int bits,
    const int8_t * __restrict__ X_q,
    const float * __restrict__ X_sc,
    float * __restrict__ Y,
    int T, int act_mode
) {
    int rg = blockIdx.x;
    int t_base = blockIdx.y * 4;
    int n_rg = R >> 4;
    if (rg >= n_rg || t_base >= T) return;

    int tblk = (t_base + 4 <= T) ? 4 : (T - t_base);
    int warp_id = threadIdx.x >> 5; /* 0..7 */
    int lane    = threadIdx.x & 31;
    int r       = lane & 15;
    int sub     = lane >> 4;
    int nb      = K >> 7;
    int out_R   = (act_mode == 1 || act_mode == 2) ? (R >> 1) : R;
    size_t bstride = (bits == 8) ? 2048u : ((bits == 2) ? 512u : 1024u);

    const uint8_t  *wt  = tiles + (size_t)rg * (size_t)nb * bstride;
    const uint16_t *wsc = scales_fp16 + (size_t)rg * (size_t)nb * 16;
    int my_lut_u8 = (int)(uint8_t)c_lut16_acc[r];
    const int lut4_pk = 0x7F26DA81;

    float vs[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int b = warp_id; b < nb; b += 8) {
        const uint32_t *wb32 = reinterpret_cast<const uint32_t *>(wt + (size_t)b * bstride);
        float ws = d_fp16_f32(__ldg(&wsc[b * 16 + r]));
        int acc[4] = {0, 0, 0, 0};

        if (bits == 4) {
            #pragma unroll
            for (int it = 0; it < 8; it++) {
                uint32_t pk = __ldg(&wb32[it * 32 + lane]);
                int wlo = d_lut16_lo(pk, my_lut_u8);
                int whi = d_lut16_hi(pk, my_lut_u8);
                int s = (it << 1) + sub;
                for (int ti = 0; ti < tblk; ti++) {
                    const int *xp = reinterpret_cast<const int *>(X_q + (size_t)(t_base + ti) * K + b * 128);
                    acc[ti] = d_dp4a(wlo, __ldg(&xp[2 * s + 0]), acc[ti]);
                    acc[ti] = d_dp4a(whi, __ldg(&xp[2 * s + 1]), acc[ti]);
                }
            }
        } else if (bits == 8) {
            #pragma unroll
            for (int it = 0; it < 16; it++) {
                uint32_t wu = __ldg(&wb32[it * 32 + lane]) ^ 0x80808080u;
                int s = (it << 1) + sub;
                for (int ti = 0; ti < tblk; ti++) {
                    const int *xp = reinterpret_cast<const int *>(X_q + (size_t)(t_base + ti) * K + b * 128);
                    acc[ti] = d_dp4a((int)wu, __ldg(&xp[s]), acc[ti]);
                }
            }
        } else {
            #pragma unroll
            for (int it = 0; it < 4; it++) {
                uint32_t pk = __ldg(&wb32[it * 32 + lane]);
                int w0 = d_lut4_crumb(pk, 0, lut4_pk);
                int w1 = d_lut4_crumb(pk, 2, lut4_pk);
                int w2 = d_lut4_crumb(pk, 4, lut4_pk);
                int w3 = d_lut4_crumb(pk, 6, lut4_pk);
                int s = (it << 1) + sub;
                for (int ti = 0; ti < tblk; ti++) {
                    const int *xp = reinterpret_cast<const int *>(X_q + (size_t)(t_base + ti) * K + b * 128);
                    acc[ti] = d_dp4a(w0, __ldg(&xp[4 * s + 0]), acc[ti]);
                    acc[ti] = d_dp4a(w1, __ldg(&xp[4 * s + 1]), acc[ti]);
                    acc[ti] = d_dp4a(w2, __ldg(&xp[4 * s + 2]), acc[ti]);
                    acc[ti] = d_dp4a(w3, __ldg(&xp[4 * s + 3]), acc[ti]);
                }
            }
        }

        for (int ti = 0; ti < tblk; ti++) {
            int sum32 = acc[ti] + d_shfl_xor_16(acc[ti]);
            if (sub == 0) vs[ti] += (float)sum32 * (ws * X_sc[(t_base + ti) * nb + b]);
        }
    }

    __shared__ float smem[8][4][16];
    if (sub == 0) {
        for (int ti = 0; ti < tblk; ti++) smem[warp_id][ti][r] = vs[ti];
    }
    __syncthreads();

    if (warp_id == 0 && sub == 0) {
        for (int ti = 0; ti < tblk; ti++) {
            smem[0][ti][r] = (smem[0][ti][r] + smem[1][ti][r] + smem[2][ti][r] + smem[3][ti][r]) +
                             (smem[4][ti][r] + smem[5][ti][r] + smem[6][ti][r] + smem[7][ti][r]);
        }
    }
    d_sync_subwarp();
    if (warp_id == 0 && sub == 0) {
        for (int ti = 0; ti < tblk; ti++) {
            float *yt = Y + (size_t)(t_base + ti) * out_R;
            if (act_mode == 1) {
                if (r < 8) {
                    float g = smem[0][ti][r], u = smem[0][ti][r + 8];
                    yt[rg * 8 + r] = (g / (1.0f + expf(-g))) * u;
                }
            } else if (act_mode == 2) {
                if (r < 8) {
                    float g = smem[0][ti][r], u = smem[0][ti][r + 8];
                    yt[rg * 8 + r] = ((4.0f * tanhf(g * 0.25f)) / (1.0f + expf(-g))) * (25.0f * tanhf(u * 0.04f));
                }
            } else if (act_mode == 3) {
                float v = d_bf16_round(smem[0][ti][r]);
                v = v > 0.0f ? v : 0.0f;
                yt[rg * 16 + r] = d_bf16_round(v * v);
            } else if (act_mode == 4) {
                yt[rg * 16 + r] = d_bf16_round(smem[0][ti][r]);
            } else {
                yt[rg * 16 + r] = smem[0][ti][r];
            }
        }
    }
}

#define HT_CAP 131072u /* power-of-2 table holding up to ~90K matrix pointers */

__global__ void k_moe_pairs_up(
    const uint8_t * __restrict__ exp_base, size_t exp_stride, size_t up_tiles_off,
    int R_up, int K_up, int bits, int act_mode,
    const int8_t * __restrict__ X_q, const float * __restrict__ X_sc,
    const int * __restrict__ pair_tok, const int * __restrict__ pair_slot,
    float * __restrict__ out_hid, int n_pairs
) {
    int rg = blockIdx.x, p = blockIdx.y;
    if (rg >= (R_up >> 4) || p >= n_pairs) return;
    int tok  = pair_tok[p];
    int slot = pair_slot[p];
    int nb   = K_up >> 7;
    int out_R = (act_mode == 1 || act_mode == 2) ? (R_up >> 1) : R_up;
    size_t bstride = (bits == 2) ? 512u : 1024u;

    const uint8_t  *ep  = exp_base + (size_t)slot * exp_stride;
    const uint16_t *wsc = reinterpret_cast<const uint16_t *>(ep) + (size_t)rg * nb * 16;
    const uint8_t  *wt  = ep + up_tiles_off + (size_t)rg * nb * bstride;

    int warp_id = threadIdx.x >> 5; /* 0..3 */
    int lane    = threadIdx.x & 31;
    int r       = lane & 15;
    int sub     = lane >> 4;
    int my_lut_u8 = (int)(uint8_t)c_lut16_acc[r];
    const int lut4_pk = 0x7F26DA81;
    const int *xp_base = reinterpret_cast<const int *>(X_q + (size_t)tok * K_up);

    float vs = 0.0f;
    for (int b = warp_id; b < nb; b += 4) {
        const uint32_t *wb32 = reinterpret_cast<const uint32_t *>(wt + (size_t)b * bstride);
        float ws = d_fp16_f32(__ldg(&wsc[b * 16 + r]));
        int acc = 0;
        if (bits == 4) {
            #pragma unroll
            for (int it = 0; it < 8; it++) {
                uint32_t pk = __ldg(&wb32[it * 32 + lane]);
                int s = (it << 1) + sub;
                acc = d_dp4a(d_lut16_lo(pk, my_lut_u8), __ldg(&xp_base[b * 32 + 2 * s + 0]), acc);
                acc = d_dp4a(d_lut16_hi(pk, my_lut_u8), __ldg(&xp_base[b * 32 + 2 * s + 1]), acc);
            }
        } else {
            #pragma unroll
            for (int it = 0; it < 4; it++) {
                uint32_t pk = __ldg(&wb32[it * 32 + lane]);
                int s = (it << 1) + sub;
                acc = d_dp4a(d_lut4_crumb(pk, 0, lut4_pk), __ldg(&xp_base[b * 32 + 4 * s + 0]), acc);
                acc = d_dp4a(d_lut4_crumb(pk, 2, lut4_pk), __ldg(&xp_base[b * 32 + 4 * s + 1]), acc);
                acc = d_dp4a(d_lut4_crumb(pk, 4, lut4_pk), __ldg(&xp_base[b * 32 + 4 * s + 2]), acc);
                acc = d_dp4a(d_lut4_crumb(pk, 6, lut4_pk), __ldg(&xp_base[b * 32 + 4 * s + 3]), acc);
            }
        }
        int sum32 = acc + d_shfl_xor_16(acc);
        if (sub == 0) vs += (float)sum32 * (ws * X_sc[tok * nb + b]);
    }
    __shared__ float sm[4][16];
    if (sub == 0) sm[warp_id][r] = vs;
    __syncthreads();
    if (warp_id == 0 && sub == 0) {
        float tot = (sm[0][r] + sm[1][r]) + (sm[2][r] + sm[3][r]);
        sm[0][r] = tot;
    }
    d_sync_subwarp();
    if (warp_id == 0 && sub == 0) {
        float *yt = out_hid + (size_t)p * out_R;
        if (act_mode == 1) {
            if (r < 8) { float g = sm[0][r], u = sm[0][r + 8]; yt[rg * 8 + r] = (g / (1.0f + expf(-g))) * u; }
        } else if (act_mode == 2) {
            if (r < 8) {
                float g = sm[0][r], u = sm[0][r + 8];
                yt[rg * 8 + r] = ((4.0f * tanhf(g * 0.25f)) / (1.0f + expf(-g))) * (25.0f * tanhf(u * 0.04f));
            }
        } else {
            float v = d_bf16_round(sm[0][r]);
            v = v > 0.0f ? v : 0.0f;
            yt[rg * 16 + r] = d_bf16_round(v * v);
        }
    }
}

static inline int hg_no_fast_prefill(void) {
    static int cached = -1;
    if (cached < 0) {
        const char *e = getenv("CLOVER_NO_FAST_PREFILL");
        cached = (e && e[0] && e[0] != '0') ? 1 : 0;
    }
    return cached;
}

/*
 * Deterministic 1-Block MoE Expert Bucketing (`B_E = 4`, 8-warp SMEM scatter, CUDA-Graph-invariant):
 *   Partitions `0..n_pairs-1` stably by `expert_id` (`0..255`) into 4-pair buckets so consecutive
 *   blocks share the `6 MB` L2 cache while each block runs at 100% SM occupancy (`1 KB` SMEM, 64 regs).
 *   Zero-weight / out-of-range padding pairs (`pair_w[p] == 0.0f`) go into trailing `slot = -1` buckets.
 */
__global__ void k_moe_build_buckets_4(
    const int * __restrict__ pair_slot, const float * __restrict__ pair_w,
    int n_pairs, int n_experts,
    int * __restrict__ d_sorted_p,
    int * __restrict__ d_bkt_slot, int * __restrict__ d_bkt_off, int * __restrict__ d_bkt_cnt,
    int * __restrict__ d_num_bkts
) {
    int tid = threadIdx.x; /* 256 threads = 8 warps */
    int wid = tid >> 5;
    int lane = tid & 31;
    __shared__ int s_cnt[257];
    __shared__ int s_off[257];
    __shared__ int s_bkt_base[257];
    __shared__ uint16_t s_bin[4096];
    __shared__ uint16_t s_wcnt[8][257];
    __shared__ int s_woff[8][257];

    s_cnt[tid] = 0;
    if (tid == 0) s_cnt[256] = 0;
    for (int idx = tid; idx < 8 * 257; idx += 256) {
        s_wcnt[idx / 257][idx % 257] = 0u;
    }
    __syncthreads();

    if (n_pairs <= 4096) {
        for (int p = tid; p < n_pairs; p += 256) {
            int s = pair_slot[p];
            float w = pair_w[p];
            int bin = (s >= 0 && s < n_experts && w != 0.0f) ? s : 256;
            s_bin[p] = (uint16_t)bin;
        }
        __syncthreads();

        int chunk = (n_pairs + 7) >> 3;
        int p_lo = wid * chunk;
        int p_hi = p_lo + chunk;
        if (p_hi > n_pairs) p_hi = n_pairs;
        if (lane == 0) {
            for (int p = p_lo; p < p_hi; p++) {
                s_wcnt[wid][s_bin[p]]++;
            }
        }
        __syncthreads();

        int c_tot = 0;
        #pragma unroll
        for (int w = 0; w < 8; w++) c_tot += (int)s_wcnt[w][tid];
        s_cnt[tid] = c_tot;
        if (tid == 0) {
            int c256 = 0;
            #pragma unroll
            for (int w = 0; w < 8; w++) c256 += (int)s_wcnt[w][256];
            s_cnt[256] = c256;
        }
        __syncthreads();

        if (tid == 0) {
            int run_p = 0, run_b = 0;
            for (int e = 0; e <= 256; e++) {
                int c = s_cnt[e];
                s_off[e] = run_p;
                s_bkt_base[e] = run_b;
                run_p += c;
                run_b += (c + 3) >> 2;
            }
            *d_num_bkts = run_b;
        }
        __syncthreads();

        int r_e = s_off[tid];
        #pragma unroll
        for (int w = 0; w < 8; w++) {
            s_woff[w][tid] = r_e;
            r_e += (int)s_wcnt[w][tid];
        }
        if (tid == 0) {
            int r_z = s_off[256];
            #pragma unroll
            for (int w = 0; w < 8; w++) {
                s_woff[w][256] = r_z;
                r_z += (int)s_wcnt[w][256];
            }
        }
        __syncthreads();

        if (lane == 0) {
            for (int p = p_lo; p < p_hi; p++) {
                uint16_t bin = s_bin[p];
                d_sorted_p[s_woff[wid][bin]++] = p;
            }
        }
    } else {
        for (int p = tid; p < n_pairs; p += 256) {
            int s = pair_slot[p];
            float w = pair_w[p];
            int bin = (s >= 0 && s < n_experts && w != 0.0f) ? s : 256;
            atomicAdd(&s_cnt[bin], 1);
        }
        __syncthreads();

        if (tid == 0) {
            int run_p = 0, run_b = 0;
            for (int e = 0; e <= 256; e++) {
                int c = s_cnt[e];
                s_off[e] = run_p;
                s_bkt_base[e] = run_b;
                run_p += c;
                run_b += (c + 3) >> 2;
            }
            *d_num_bkts = run_b;
        }
        __syncthreads();

        int my_cur = s_off[tid];
        int cur256 = s_off[256];
        for (int p = 0; p < n_pairs; p++) {
            int s = pair_slot[p];
            float w = pair_w[p];
            int bin = (s >= 0 && s < n_experts && w != 0.0f) ? s : 256;
            if (bin == tid) d_sorted_p[my_cur++] = p;
            if (tid == 0 && bin == 256) d_sorted_p[cur256++] = p;
        }
    }

    int c_e = s_cnt[tid];
    int nb_e = (c_e + 3) >> 2;
    int bb_e = s_bkt_base[tid];
    int bo_e = s_off[tid];
    for (int k = 0; k < nb_e; k++) {
        int rem = c_e - (k << 2);
        d_bkt_slot[bb_e + k] = tid;
        d_bkt_off[bb_e + k]  = bo_e + (k << 2);
        d_bkt_cnt[bb_e + k]  = rem < 4 ? rem : 4;
    }
    if (tid == 0 && s_cnt[256] > 0) {
        int c_z = s_cnt[256];
        int nb_z = (c_z + 3) >> 2;
        int bb_z = s_bkt_base[256];
        int bo_z = s_off[256];
        for (int k = 0; k < nb_z; k++) {
            int rem = c_z - (k << 2);
            d_bkt_slot[bb_z + k] = -1;
            d_bkt_off[bb_z + k]  = bo_z + (k << 2);
            d_bkt_cnt[bb_z + k]  = rem < 4 ? rem : 4;
        }
    }
}

/*
 * High-Occupancy Expert-Grouped HG4 MoE Up-Projection (`B_E <= 4`, `1 KB` SMEM, 64 regs -> 100% SM occupancy,
 * `0 ULP` bit-identical on active pairs; canonical `+0.0f` on zero-weight padding pairs).
 */
__global__ void k_moe_grouped_up_4(
    const uint8_t * __restrict__ exp_base, size_t exp_stride, size_t up_tiles_off,
    int R_up, int K_up, int bits, int act_mode,
    const int8_t * __restrict__ X_q, const float * __restrict__ X_sc,
    const int * __restrict__ pair_tok,
    const int * __restrict__ d_sorted_p,
    const int * __restrict__ d_bkt_slot, const int * __restrict__ d_bkt_off,
    const int * __restrict__ d_bkt_cnt, const int * __restrict__ d_num_bkts,
    float * __restrict__ out_hid
) {
    int rg = blockIdx.x, bi = blockIdx.y;
    if (rg >= (R_up >> 4) || bi >= __ldg(d_num_bkts)) return;
    int slot  = d_bkt_slot[bi];
    int b_off = d_bkt_off[bi];
    int cnt   = d_bkt_cnt[bi];
    int out_R = (act_mode == 1 || act_mode == 2) ? (R_up >> 1) : R_up;
    int tid   = threadIdx.x; /* 128 threads */

    if (slot < 0) {
        for (int m = 0; m < cnt; m++) {
            int p = d_sorted_p[b_off + m];
            if (act_mode == 1 || act_mode == 2) {
                if (tid < 8) out_hid[(size_t)p * out_R + rg * 8 + tid] = 0.0f;
            } else {
                if (tid < 16) out_hid[(size_t)p * out_R + rg * 16 + tid] = 0.0f;
            }
        }
        return;
    }

    int p0 = d_sorted_p[b_off + 0];
    int p1 = (cnt > 1) ? d_sorted_p[b_off + 1] : p0;
    int p2 = (cnt > 2) ? d_sorted_p[b_off + 2] : p0;
    int p3 = (cnt > 3) ? d_sorted_p[b_off + 3] : p0;
    int t0 = pair_tok[p0];
    int t1 = (cnt > 1) ? pair_tok[p1] : t0;
    int t2 = (cnt > 2) ? pair_tok[p2] : t0;
    int t3 = (cnt > 3) ? pair_tok[p3] : t0;

    const int *xp0 = reinterpret_cast<const int *>(X_q + (size_t)t0 * K_up);
    const int *xp1 = reinterpret_cast<const int *>(X_q + (size_t)t1 * K_up);
    const int *xp2 = reinterpret_cast<const int *>(X_q + (size_t)t2 * K_up);
    const int *xp3 = reinterpret_cast<const int *>(X_q + (size_t)t3 * K_up);

    int nb = K_up >> 7;
    size_t bstride = (bits == 2) ? 512u : 1024u;
    const uint8_t  *ep  = exp_base + (size_t)slot * exp_stride;
    const uint16_t *wsc = reinterpret_cast<const uint16_t *>(ep) + (size_t)rg * nb * 16;
    const uint8_t  *wt  = ep + up_tiles_off + (size_t)rg * nb * bstride;

    int warp_id = tid >> 5;
    int lane    = tid & 31;
    int r       = lane & 15;
    int sub     = lane >> 4;
    int my_lut_u8 = (int)(uint8_t)c_lut16_acc[r];
    const int lut4_pk = 0x7F26DA81;

    float vs0 = 0.0f, vs1 = 0.0f, vs2 = 0.0f, vs3 = 0.0f;
    for (int b = warp_id; b < nb; b += 4) {
        const uint32_t *wb32 = reinterpret_cast<const uint32_t *>(wt + (size_t)b * bstride);
        float ws = d_fp16_f32(__ldg(&wsc[b * 16 + r]));
        int a0 = 0, a1 = 0, a2 = 0, a3 = 0;

        if (bits == 4) {
            #pragma unroll
            for (int it = 0; it < 8; it++) {
                uint32_t pk = __ldg(&wb32[it * 32 + lane]);
                int w0 = d_lut16_lo(pk, my_lut_u8);
                int w1 = d_lut16_hi(pk, my_lut_u8);
                int col = b * 32 + (((it << 1) + sub) << 1);
                a0 = d_dp4a(w0, __ldg(&xp0[col + 0]), a0);
                a0 = d_dp4a(w1, __ldg(&xp0[col + 1]), a0);
                if (cnt > 1) {
                    a1 = d_dp4a(w0, __ldg(&xp1[col + 0]), a1);
                    a1 = d_dp4a(w1, __ldg(&xp1[col + 1]), a1);
                }
                if (cnt > 2) {
                    a2 = d_dp4a(w0, __ldg(&xp2[col + 0]), a2);
                    a2 = d_dp4a(w1, __ldg(&xp2[col + 1]), a2);
                }
                if (cnt > 3) {
                    a3 = d_dp4a(w0, __ldg(&xp3[col + 0]), a3);
                    a3 = d_dp4a(w1, __ldg(&xp3[col + 1]), a3);
                }
            }
        } else {
            #pragma unroll
            for (int it = 0; it < 4; it++) {
                uint32_t pk = __ldg(&wb32[it * 32 + lane]);
                int w0 = d_lut4_crumb(pk, 0, lut4_pk);
                int w1 = d_lut4_crumb(pk, 2, lut4_pk);
                int w2 = d_lut4_crumb(pk, 4, lut4_pk);
                int w3 = d_lut4_crumb(pk, 6, lut4_pk);
                int col = b * 32 + (((it << 1) + sub) << 2);
                a0 = d_dp4a(w0, __ldg(&xp0[col + 0]), a0); a0 = d_dp4a(w1, __ldg(&xp0[col + 1]), a0);
                a0 = d_dp4a(w2, __ldg(&xp0[col + 2]), a0); a0 = d_dp4a(w3, __ldg(&xp0[col + 3]), a0);
                if (cnt > 1) {
                    a1 = d_dp4a(w0, __ldg(&xp1[col + 0]), a1); a1 = d_dp4a(w1, __ldg(&xp1[col + 1]), a1);
                    a1 = d_dp4a(w2, __ldg(&xp1[col + 2]), a1); a1 = d_dp4a(w3, __ldg(&xp1[col + 3]), a1);
                }
                if (cnt > 2) {
                    a2 = d_dp4a(w0, __ldg(&xp2[col + 0]), a2); a2 = d_dp4a(w1, __ldg(&xp2[col + 1]), a2);
                    a2 = d_dp4a(w2, __ldg(&xp2[col + 2]), a2); a2 = d_dp4a(w3, __ldg(&xp2[col + 3]), a2);
                }
                if (cnt > 3) {
                    a3 = d_dp4a(w0, __ldg(&xp3[col + 0]), a3); a3 = d_dp4a(w1, __ldg(&xp3[col + 1]), a3);
                    a3 = d_dp4a(w2, __ldg(&xp3[col + 2]), a3); a3 = d_dp4a(w3, __ldg(&xp3[col + 3]), a3);
                }
            }
        }
        int s0 = a0 + d_shfl_xor_16(a0);
        int s1 = a1 + d_shfl_xor_16(a1);
        int s2 = a2 + d_shfl_xor_16(a2);
        int s3 = a3 + d_shfl_xor_16(a3);
        if (sub == 0) {
            vs0 += (float)s0 * (ws * X_sc[t0 * nb + b]);
            if (cnt > 1) vs1 += (float)s1 * (ws * X_sc[t1 * nb + b]);
            if (cnt > 2) vs2 += (float)s2 * (ws * X_sc[t2 * nb + b]);
            if (cnt > 3) vs3 += (float)s3 * (ws * X_sc[t3 * nb + b]);
        }
    }

    __shared__ float sm[4][4][16]; /* 1,024 B SMEM */
    if (sub == 0) {
        sm[0][warp_id][r] = vs0;
        sm[1][warp_id][r] = vs1;
        sm[2][warp_id][r] = vs2;
        sm[3][warp_id][r] = vs3;
    }
    __syncthreads();

    if (warp_id < cnt) {
        int out_p = (warp_id == 0) ? p0 : ((warp_id == 1) ? p1 : ((warp_id == 2) ? p2 : p3));
        float tot = (sm[warp_id][0][r] + sm[warp_id][1][r]) + (sm[warp_id][2][r] + sm[warp_id][3][r]);
        float u_hi = d_shfl_xor_f32(tot, 8);
        if (sub == 0) {
            float *yt = out_hid + (size_t)out_p * out_R;
            if (act_mode == 1) {
                if (r < 8) { yt[rg * 8 + r] = (tot / (1.0f + expf(-tot))) * u_hi; }
            } else if (act_mode == 2) {
                if (r < 8) {
                    yt[rg * 8 + r] = ((4.0f * tanhf(tot * 0.25f)) / (1.0f + expf(-tot))) * (25.0f * tanhf(u_hi * 0.04f));
                }
            } else {
                float v = d_bf16_round(tot);
                v = v > 0.0f ? v : 0.0f;
                yt[rg * 16 + r] = d_bf16_round(v * v);
            }
        }
    }
}

__global__ void k_moe_pairs_rot_quant(
    const uint8_t * __restrict__ exp_base, size_t exp_stride, size_t dn_blob_off,
    const float * __restrict__ hid, const int * __restrict__ pair_slot,
    int K_dn, int n_pairs, int8_t * __restrict__ Z_q, float * __restrict__ Z_sc
) {
    int b = blockIdx.x, p = blockIdx.y, tid = threadIdx.x;
    int nb = K_dn >> 7;
    if (b >= nb || p >= n_pairs) return;
    int slot = pair_slot[p];
    const float *pre_diag = reinterpret_cast<const float *>(exp_base + (size_t)slot * exp_stride + dn_blob_off + 8u);

    __shared__ float s_wmax[4];
    __shared__ int32_t s_iv[128];

    int col = b * 128 + tid;
    float val = hid[(size_t)p * K_dn + col] * __ldg(&pre_diag[col]);
    int lane = tid & 31, wid = tid >> 5;
    float amax = fabsf(val);
    #pragma unroll
    for (int m = 16; m > 0; m >>= 1) {
        #ifdef __HIP_PLATFORM_AMD__
        amax = fmaxf(amax, __shfl_xor(amax, m, 32));
        #else
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, m));
        #endif
    }
    if (lane == 0) s_wmax[wid] = amax;
    __syncthreads();
    float max_abs = fmaxf(fmaxf(s_wmax[0], s_wmax[1]), fmaxf(s_wmax[2], s_wmax[3]));
    if (max_abs < 1e-12f || !isfinite(max_abs)) {
        if (tid == 0) Z_sc[p * nb + b] = 0.0f;
        Z_q[(size_t)p * K_dn + col] = 0;
        return;
    }

    float in_sc = max_abs * (1.0f / 2048.0f);
    int32_t iv = (int32_t)rintf(fminf(2048.0f, fmaxf(-2048.0f, val * (2048.0f / max_abs))));
    #pragma unroll
    for (int h = 1; h < 32; h <<= 1) {
        #ifdef __HIP_PLATFORM_AMD__
        int32_t pr = __shfl_xor(iv, h, 32);
        #else
        int32_t pr = __shfl_xor_sync(0xffffffffu, iv, h);
        #endif
        iv = ((lane & h) == 0) ? (iv + pr) : (pr - iv);
    }
    s_iv[tid] = iv;
    __syncthreads();
    int32_t a0 = s_iv[lane], a1 = s_iv[lane + 32], a2 = s_iv[lane + 64], a3 = s_iv[lane + 96];
    int32_t b0 = a0 + a1, b1 = a0 - a1, b2 = a2 + a3, b3 = a2 - a3;
    int32_t rv = (wid == 0) ? (b0 + b2) : ((wid == 1) ? (b1 + b3) : ((wid == 2) ? (b0 - b2) : (b1 - b3)));

    float rmax = (float)(rv < 0 ? -rv : rv);
    #pragma unroll
    for (int m = 16; m > 0; m >>= 1) {
        #ifdef __HIP_PLATFORM_AMD__
        rmax = fmaxf(rmax, __shfl_xor(rmax, m, 32));
        #else
        rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, m));
        #endif
    }
    if (lane == 0) s_wmax[wid] = rmax;
    __syncthreads();
    int32_t max_rot = (int32_t)fmaxf(fmaxf(s_wmax[0], s_wmax[1]), fmaxf(s_wmax[2], s_wmax[3]));
    if (max_rot == 0) {
        if (tid == 0) Z_sc[p * nb + b] = 0.0f;
        Z_q[(size_t)p * K_dn + col] = 0;
    } else {
        if (tid == 0) Z_sc[p * nb + b] = (in_sc * (float)max_rot) * (0.08838834764831845f / 127.0f);
        Z_q[(size_t)p * K_dn + col] = (int8_t)rintf(fminf(127.0f, fmaxf(-127.0f, (float)rv * (127.0f / (float)max_rot))));
    }
}

__global__ void k_moe_pairs_down(
    const uint8_t * __restrict__ exp_base, size_t exp_stride, size_t dn_blob_off,
    int R_dn, int K_dn, int bits, int bf16_dn_round,
    const int8_t * __restrict__ Z_q, const float * __restrict__ Z_sc,
    const int * __restrict__ pair_tok, const int * __restrict__ pair_slot, const float * __restrict__ pair_w,
    float * __restrict__ out_sum, int n_pairs
) {
    int rg = blockIdx.x, p = blockIdx.y;
    if (rg >= (R_dn >> 4) || p >= n_pairs) return;
    int tok  = (pair_tok != NULL) ? pair_tok[p] : 0;
    int slot = pair_slot[p];
    int nb   = K_dn >> 7;
    size_t bstride = (bits == 2) ? 512u : 1024u;

    const uint8_t  *dn  = exp_base + (size_t)slot * exp_stride + dn_blob_off;
    const uint16_t *wsc = reinterpret_cast<const uint16_t *>(dn + 8u + (size_t)K_dn * 4u) + (size_t)rg * nb * 16;
    const uint8_t  *wt  = dn + 8u + (size_t)K_dn * 4u + (size_t)R_dn * nb * 2u + (size_t)rg * nb * bstride;

    int warp_id = threadIdx.x >> 5;
    int lane    = threadIdx.x & 31;
    int r       = lane & 15;
    int sub     = lane >> 4;
    int my_lut_u8 = (int)(uint8_t)c_lut16_acc[r];
    const int lut4_pk = 0x7F26DA81;
    const int *zp_base = reinterpret_cast<const int *>(Z_q + (size_t)p * K_dn);

    float vs = 0.0f;
    for (int b = warp_id; b < nb; b += 4) {
        const uint32_t *wb32 = reinterpret_cast<const uint32_t *>(wt + (size_t)b * bstride);
        float ws = d_fp16_f32(__ldg(&wsc[b * 16 + r]));
        int acc = 0;
        if (bits == 4) {
            #pragma unroll
            for (int it = 0; it < 8; it++) {
                uint32_t pk = __ldg(&wb32[it * 32 + lane]);
                int s = (it << 1) + sub;
                acc = d_dp4a(d_lut16_lo(pk, my_lut_u8), __ldg(&zp_base[b * 32 + 2 * s + 0]), acc);
                acc = d_dp4a(d_lut16_hi(pk, my_lut_u8), __ldg(&zp_base[b * 32 + 2 * s + 1]), acc);
            }
        } else {
            #pragma unroll
            for (int it = 0; it < 4; it++) {
                uint32_t pk = __ldg(&wb32[it * 32 + lane]);
                int s = (it << 1) + sub;
                acc = d_dp4a(d_lut4_crumb(pk, 0, lut4_pk), __ldg(&zp_base[b * 32 + 4 * s + 0]), acc);
                acc = d_dp4a(d_lut4_crumb(pk, 2, lut4_pk), __ldg(&zp_base[b * 32 + 4 * s + 1]), acc);
                acc = d_dp4a(d_lut4_crumb(pk, 4, lut4_pk), __ldg(&zp_base[b * 32 + 4 * s + 2]), acc);
                acc = d_dp4a(d_lut4_crumb(pk, 6, lut4_pk), __ldg(&zp_base[b * 32 + 4 * s + 3]), acc);
            }
        }
        int sum32 = acc + d_shfl_xor_16(acc);
        if (sub == 0) vs += (float)sum32 * (ws * Z_sc[p * nb + b]);
    }
    __shared__ float sm[4][16];
    if (sub == 0) sm[warp_id][r] = vs;
    __syncthreads();
    if (warp_id == 0 && sub == 0) {
        float tot = (sm[0][r] + sm[1][r]) + (sm[2][r] + sm[3][r]);
        if (bf16_dn_round) tot = d_bf16_round(tot);
        if (pair_tok == NULL) {
            out_sum[(size_t)p * R_dn + rg * 16 + r] = tot * pair_w[p];
        } else {
            atomicAdd(&out_sum[(size_t)tok * R_dn + rg * 16 + r], tot * pair_w[p]);
        }
    }
}

typedef struct {
    const uint8_t *h_tiles;
    uint8_t  *d_tiles;
    uint16_t *d_scales;
    float    *d_pre_diag;
    int       dev;
    int       status; /* 0 = empty, 1 = resident in VRAM, -1 = skipped (VRAM full) */
} cache_slot_t;

static pthread_mutex_t g_mu = PTHREAD_MUTEX_INITIALIZER;
static int g_inited = 0;
static int g_enabled = 0;
static int g_gpus[8];
static int g_n_gpus = 0;
static int g_rr_gpu = 0;
static pthread_mutex_t g_dev_mu[8];
static cache_slot_t g_ht[HT_CAP];

static int8_t  *g_dxq[8], *g_dzq[8];
static float   *g_dxsc[8], *g_dzsc[8], *g_dhid[8], *g_dy[8], *g_dpw[8], *g_dxf32[8];
static int     *g_dptok[8], *g_dpslot[8], *g_dargmax[8];
static uint8_t *g_dstage[8];
static uint8_t *g_pin_in[8], *g_pin_out[8];
static size_t   g_dxq_cap[8], g_dxsc_cap[8], g_dy_cap[8], g_dxf32_cap[8], g_dstage_cap[8];
static size_t   g_pin_in_cap[8], g_pin_out_cap[8];
static size_t   g_dzq_cap[8], g_dzsc_cap[8], g_dhid_cap[8], g_dpair_cap[8];
static cudaStream_t g_st[8];

static int ensure_pinned_bufs_locked(int dev, size_t need_in, size_t need_out) {
    if (need_in > g_pin_in_cap[dev]) {
        size_t nb = need_in < (2u << 20) ? (2u << 20) : (need_in * 2u);
        uint8_t *p = NULL;
        if (cudaMallocHost(&p, nb) != cudaSuccess) { cudaGetLastError(); return 0; }
        if (g_pin_in[dev]) cudaFreeHost(g_pin_in[dev]);
        g_pin_in[dev] = p;
        g_pin_in_cap[dev] = nb;
    }
    if (need_out > g_pin_out_cap[dev]) {
        size_t nb = need_out < (2u << 20) ? (2u << 20) : (need_out * 2u);
        uint8_t *p = NULL;
        if (cudaMallocHost(&p, nb) != cudaSuccess) { cudaGetLastError(); return 0; }
        if (g_pin_out[dev]) cudaFreeHost(g_pin_out[dev]);
        g_pin_out[dev] = p;
        g_pin_out_cap[dev] = nb;
    }
    return 1;
}

static void ensure_init_locked(void) {
    if (g_inited) return;
    g_inited = 1;
    for (int i = 0; i < 8; i++) pthread_mutex_init(&g_dev_mu[i], NULL);
    const char *env = getenv("CLOVER_CUDA_GPUS");
    if (env && (strcmp(env, "none") == 0 || strcmp(env, "off") == 0 || strcmp(env, "cpu") == 0)) {
        g_enabled = 0;
        return;
    }
    static const int8_t lut16[16] = {-127,-96,-75,-58,-44,-31,-18,-6,6,18,31,44,58,75,96,127};
    if (!env || !env[0] || strcmp(env, "auto") == 0 || strcmp(env, "all") == 0) {
        int ndev = 0;
        if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev <= 0) {
            cudaGetLastError();
            g_enabled = 0;
            return;
        }
        if (ndev > 8) ndev = 8;
        for (int id = 0; id < ndev; id++) {
            if (cudaSetDevice(id) == cudaSuccess) {
                cudaMemcpyToSymbol(c_lut16_acc, lut16, 16);
                cudaStreamCreate(&g_st[id]);
                g_gpus[g_n_gpus++] = id;
            }
        }
        g_enabled = (g_n_gpus > 0);
        return;
    }
    char buf[128];
    snprintf(buf, sizeof(buf), "%s", env);
    char *tok = strtok(buf, ",");
    while (tok && g_n_gpus < 8) {
        int id = atoi(tok);
        if (cudaSetDevice(id) == cudaSuccess) {
            cudaMemcpyToSymbol(c_lut16_acc, lut16, 16);
            cudaStreamCreate(&g_st[id]);
            g_gpus[g_n_gpus++] = id;
        }
        tok = strtok(NULL, ",");
    }
    g_enabled = (g_n_gpus > 0);
}

static inline uint32_t ptr_hash(const void *p) {
    uint64_t x = (uint64_t)(uintptr_t)p;
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    return (uint32_t)x & (HT_CAP - 1u);
}

/* Most-Free Balanced GPU selector: spreads trunk, router, and state allocations evenly across ALL `g_n_gpus` GPUs! */
static int pick_best_fit_gpu_locked(size_t need_b, size_t floor_b) {
    int best_dev = -1;
    size_t best_free = 0;
    for (int a = 0; a < g_n_gpus; a++) {
        int dev = g_gpus[(g_rr_gpu + a) % g_n_gpus];
        cudaSetDevice(dev);
        size_t free_b = 0, tot_b = 0;
        if (cudaMemGetInfo(&free_b, &tot_b) == cudaSuccess && free_b > need_b + floor_b) {
            if (free_b > best_free) {
                best_free = free_b;
                best_dev = dev;
            }
        }
    }
    if (best_dev >= 0) g_rr_gpu = (g_rr_gpu + 1) % g_n_gpus;
    return best_dev;
}

typedef struct {
    const uint8_t *h_base;
    uint32_t       n_exp_total;
    uint32_t       shard_len;
    size_t         exp_stride;
    int            ep_ways;
    int            devs[8];
    uint8_t       *d_shards[8];
    uint32_t       shard_cnt[8];
} striped_exp_entry_t;

#define MAX_STRIPED_EXPS 512
static striped_exp_entry_t g_striped_exps[MAX_STRIPED_EXPS];
static int g_n_striped_exps = 0;

static const striped_exp_entry_t *find_striped_exp_locked(const uint8_t *h_base) {
    for (int i = 0; i < g_n_striped_exps; i++) {
        if (g_striped_exps[i].h_base == h_base) return &g_striped_exps[i];
    }
    return NULL;
}

typedef struct {
    int            dev;
    uint8_t       *d_dst;
    const uint8_t *h_src;
    size_t         nbytes;
} stripe_copy_task_t;

static void *stripe_copy_worker(void *arg) {
    stripe_copy_task_t *t = reinterpret_cast<stripe_copy_task_t *>(arg);
    cudaSetDevice(t->dev);
    const size_t chunk = (size_t)64 << 20; /* 64 MiB chunks -> parallel FUSE read + immediate MADV_DONTNEED */
    size_t off = 0;
    while (off < t->nbytes) {
        size_t nb = (t->nbytes - off < chunk) ? (t->nbytes - off) : chunk;
        cudaMemcpy(t->d_dst + off, t->h_src + off, nb, cudaMemcpyHostToDevice);
        release_host_pages(t->h_src + off, nb);
        off += nb;
    }
    return NULL;
}

extern "C" int hg_cuda_prepin_blob(const uint8_t *h_base, size_t total_b);

extern "C" int hg_cuda_prepin_striped(const uint8_t *h_base, uint32_t n_exp_total, size_t exp_stride) {
    if (!h_base || n_exp_total == 0 || exp_stride == 0) return 0;
    pthread_mutex_lock(&g_mu);
    ensure_init_locked();
    if (!g_enabled || g_n_gpus <= 0) { pthread_mutex_unlock(&g_mu); return 0; }
    if (g_n_gpus == 1) {
        pthread_mutex_unlock(&g_mu);
        return hg_cuda_prepin_blob(h_base, (size_t)n_exp_total * exp_stride);
    }
    if (find_striped_exp_locked(h_base) != NULL) {
        pthread_mutex_unlock(&g_mu);
        return 1;
    }
    if (g_n_striped_exps >= MAX_STRIPED_EXPS) {
        pthread_mutex_unlock(&g_mu);
        return 0;
    }

    int ep = g_n_gpus;
    uint32_t shard_len = (n_exp_total + (uint32_t)ep - 1u) / (uint32_t)ep;
    striped_exp_entry_t ent;
    memset(&ent, 0, sizeof(ent));
    ent.h_base      = h_base;
    ent.n_exp_total = n_exp_total;
    ent.shard_len   = shard_len;
    ent.exp_stride  = exp_stride;
    ent.ep_ways     = ep;

    int ok = 1;
    size_t need_arr[8] = {0};
    uint32_t slo_arr[8] = {0};
    for (int g = 0; g < ep; g++) {
        int dev = g_gpus[g];
        ent.devs[g] = dev;
        uint32_t s_lo = (uint32_t)g * shard_len;
        uint32_t cnt  = (s_lo >= n_exp_total) ? 0u : ((s_lo + shard_len <= n_exp_total) ? shard_len : (n_exp_total - s_lo));
        ent.shard_cnt[g] = cnt;
        slo_arr[g] = s_lo;
        if (cnt == 0) continue;
        size_t need_b = (size_t)cnt * exp_stride;
        need_arr[g] = need_b;
        cudaSetDevice(dev);
        size_t free_b = 0, tot_b = 0;
        if (cudaMemGetInfo(&free_b, &tot_b) != cudaSuccess || free_b <= need_b + ((size_t)2048 << 20)) {
            ok = 0;
            break;
        }
        if (cudaMalloc(&ent.d_shards[g], need_b) != cudaSuccess) {
            cudaGetLastError();
            ok = 0;
            break;
        }
    }

    if (!ok) {
        for (int g = 0; g < ep; g++) {
            if (ent.d_shards[g]) {
                cudaSetDevice(ent.devs[g]);
                cudaFree(ent.d_shards[g]);
            }
        }
        pthread_mutex_unlock(&g_mu);
        return 0;
    }

    /* Release global lock while 8 parallel threads stream [s_lo..s_hi) from Volume FUSE -> 8 PCIe Gen5 GPUs simultaneously! */
    pthread_mutex_unlock(&g_mu);
    stripe_copy_task_t tasks[8];
    pthread_t tids[8];
    int spawned[8] = {0};
    for (int g = 0; g < ep; g++) {
        if (need_arr[g] == 0) continue;
        tasks[g].dev    = ent.devs[g];
        tasks[g].d_dst  = ent.d_shards[g];
        tasks[g].h_src  = h_base + (size_t)slo_arr[g] * exp_stride;
        tasks[g].nbytes = need_arr[g];
        if (pthread_create(&tids[g], NULL, stripe_copy_worker, &tasks[g]) == 0) {
            spawned[g] = 1;
        } else {
            stripe_copy_worker(&tasks[g]);
        }
    }
    for (int g = 0; g < ep; g++) {
        if (spawned[g]) pthread_join(tids[g], NULL);
    }

    pthread_mutex_lock(&g_mu);
    if (g_n_striped_exps < MAX_STRIPED_EXPS) {
        g_striped_exps[g_n_striped_exps++] = ent;
    }
    pthread_mutex_unlock(&g_mu);
    return 1;
}

extern "C" int hg_cuda_prepin_blob(const uint8_t *h_base, size_t total_b) {
    if (!h_base || total_b == 0) return 0;
    pthread_mutex_lock(&g_mu);
    ensure_init_locked();
    if (!g_enabled) { pthread_mutex_unlock(&g_mu); return 0; }

    uint32_t idx = ptr_hash(h_base);
    cache_slot_t *slot = NULL;
    for (uint32_t probe = 0; probe < 1024u; probe++) {
        cache_slot_t *s = &g_ht[(idx + probe) & (HT_CAP - 1u)];
        if (s->status == 0) { slot = s; break; }
        if (s->h_tiles == h_base) { slot = s; break; }
    }
    if (!slot) { pthread_mutex_unlock(&g_mu); return 0; }
    if (slot->status == 1) { pthread_mutex_unlock(&g_mu); return 1; }
    if (slot->status == -1) { pthread_mutex_unlock(&g_mu); return 0; }

    size_t floor_b = (total_b >= ((size_t)4 << 30)) ? ((size_t)768 * 1024 * 1024) : ((size_t)1280 * 1024 * 1024);
    int dev = pick_best_fit_gpu_locked(total_b, floor_b);
    if (dev >= 0) {
        cudaSetDevice(dev);
        uint8_t *dt = NULL;
        if (cudaMalloc(&dt, total_b) == cudaSuccess) {
            cudaMemcpy(dt, h_base, total_b, cudaMemcpyHostToDevice);
            release_host_pages(h_base, total_b);
            slot->h_tiles = h_base;
            slot->d_tiles = dt;
            slot->d_scales = NULL;
            slot->dev = dev;
            slot->status = 1;
            pthread_mutex_unlock(&g_mu);
            return 1;
        }
        cudaGetLastError();
    }
    slot->h_tiles = h_base;
    slot->status = -1;
    pthread_mutex_unlock(&g_mu);
    return 0;
}

extern "C" int hg_cuda_try_matmul(
    const uint8_t *h_tiles, const uint16_t *h_scales,
    uint32_t R, uint32_t K, uint32_t bits,
    const int8_t *h_xq, const float *h_xsc,
    float *h_Y, int T, int act_mode
) {
    /* Only offload trunk / head / large shared matrices (>= 1 MiB or T >= 4) so tiny single-expert CPU L2 calls stay zero-overhead */
    size_t nb = K / 128u;
    size_t bstride = (bits == 8u) ? 2048u : ((bits == 2u) ? 512u : 1024u);
    size_t tiles_b = (size_t)(R / 16u) * nb * bstride;
    size_t scales_b = (size_t)R * nb * 2u;
    if (T <= 0 || (R & 15u) != 0 || (K & 127u) != 0) return 0;
    if (tiles_b < (size_t)128 * 1024 && T < 4) return 0;

    pthread_mutex_lock(&g_mu);
    ensure_init_locked();
    if (!g_enabled) { pthread_mutex_unlock(&g_mu); return 0; }

    uint32_t idx = ptr_hash(h_tiles);
    cache_slot_t *slot = NULL;
    for (uint32_t probe = 0; probe < 1024u; probe++) {
        cache_slot_t *s = &g_ht[(idx + probe) & (HT_CAP - 1u)];
        if (s->status == 0) { slot = s; break; }
        if (s->h_tiles == h_tiles) { slot = s; break; }
    }
    if (!slot || slot->status == -1) { pthread_mutex_unlock(&g_mu); return 0; }

    if (slot->status == 0) {
        int dev_pick = pick_best_fit_gpu_locked(tiles_b + scales_b, (size_t)1280 * 1024 * 1024);
        int placed = 0;
        if (dev_pick >= 0) {
            cudaSetDevice(dev_pick);
            uint8_t *dt = NULL; uint16_t *ds = NULL;
            if (cudaMalloc(&dt, tiles_b) == cudaSuccess && cudaMalloc(&ds, scales_b) == cudaSuccess) {
                cudaMemcpy(dt, h_tiles, tiles_b, cudaMemcpyHostToDevice);
                cudaMemcpy(ds, h_scales, scales_b, cudaMemcpyHostToDevice);
                if (R < 65536u && tiles_b >= (size_t)16 * 1024 * 1024) {
                    release_host_pages(h_tiles, tiles_b);
                    release_host_pages(h_scales, scales_b);
                }
                slot->h_tiles = h_tiles;
                slot->d_tiles = dt;
                slot->d_scales = ds;
                slot->dev = dev_pick;
                slot->status = 1;
                placed = 1;
            } else {
                if (dt) cudaFree(dt);
                if (ds) cudaFree(ds);
                cudaGetLastError();
            }
        }
        if (!placed) {
            slot->h_tiles = h_tiles;
            slot->status = -1;
            pthread_mutex_unlock(&g_mu);
            return 0;
        }
    }

    int dev = slot->dev;
    const uint8_t *d_tiles_ptr = slot->d_tiles;
    const uint16_t *d_scales_ptr = slot->d_scales;
    pthread_mutex_unlock(&g_mu);

    pthread_mutex_lock(&g_dev_mu[dev]);
    cudaSetDevice(dev);
    cudaStream_t st = g_st[dev];
    size_t xq_b  = (size_t)T * K;
    size_t xsc_b = (size_t)T * nb * sizeof(float);
    int out_R = (act_mode == 1 || act_mode == 2) ? (int)(R / 2u) : (int)R;
    size_t y_b   = (size_t)T * (size_t)out_R * sizeof(float);

    #define ENSURE_MAT_BUF(ptr, cap, need, T_elem) do { \
        if ((need) > (cap)) { \
            size_t new_b = (need) * 2; \
            T_elem *np_ = NULL; \
            if (cudaMalloc(&np_, new_b) != cudaSuccess) { \
                cudaGetLastError(); \
                pthread_mutex_unlock(&g_dev_mu[dev]); \
                return 0; \
            } \
            if (ptr) cudaFree(ptr); \
            (ptr) = np_; \
            (cap) = new_b; \
        } \
    } while (0)
    ENSURE_MAT_BUF(g_dxq[dev],  g_dxq_cap[dev],  xq_b,  int8_t);
    ENSURE_MAT_BUF(g_dxsc[dev], g_dxsc_cap[dev], xsc_b, float);
    ENSURE_MAT_BUF(g_dy[dev],   g_dy_cap[dev],   y_b,   float);

    size_t align_xq = (xq_b + 15u) & ~(size_t)15u;
    size_t pack_in_b = align_xq + xsc_b;
    if (pack_in_b <= (8u << 20) && y_b <= (8u << 20) && ensure_pinned_bufs_locked(dev, pack_in_b, y_b)) {
        ENSURE_MAT_BUF(g_dstage[dev], g_dstage_cap[dev], pack_in_b, uint8_t);
        #undef ENSURE_MAT_BUF
        memcpy(g_pin_in[dev], h_xq, xq_b);
        memcpy(g_pin_in[dev] + align_xq, h_xsc, xsc_b);
        cudaMemcpyAsync(g_dstage[dev], g_pin_in[dev], pack_in_b, cudaMemcpyHostToDevice, st);
        const int8_t *dxq_use  = reinterpret_cast<const int8_t *>(g_dstage[dev]);
        const float  *dxsc_use = reinterpret_cast<const float *>(g_dstage[dev] + align_xq);
        k_hg_accel_16r<<<dim3(R >> 4, (T + 3) / 4), 256, 0, st>>>(
            d_tiles_ptr, d_scales_ptr, (int)R, (int)K, (int)bits,
            dxq_use, dxsc_use, g_dy[dev], T, act_mode
        );
        cudaMemcpyAsync(g_pin_out[dev], g_dy[dev], y_b, cudaMemcpyDeviceToHost, st);
        cudaStreamSynchronize(st);
        memcpy(h_Y, g_pin_out[dev], y_b);
    } else {
        cudaMemcpyAsync(g_dxq[dev],  h_xq,  xq_b,  cudaMemcpyHostToDevice, st);
        cudaMemcpyAsync(g_dxsc[dev], h_xsc, xsc_b, cudaMemcpyHostToDevice, st);
        k_hg_accel_16r<<<dim3(R >> 4, (T + 3) / 4), 256, 0, st>>>(
            d_tiles_ptr, d_scales_ptr, (int)R, (int)K, (int)bits,
            g_dxq[dev], g_dxsc[dev], g_dy[dev], T, act_mode
        );
        cudaMemcpyAsync(h_Y, g_dy[dev], y_b, cudaMemcpyDeviceToHost, st);
        cudaStreamSynchronize(st);
    }
    pthread_mutex_unlock(&g_dev_mu[dev]);
    return 1;
}

extern "C" int hg_cuda_try_moe_pairs(
    const uint8_t *h_exp_base, uint32_t n_exp_total, size_t exp_stride,
    size_t up_tiles_off, size_t dn_blob_off,
    uint32_t R_up, uint32_t K_up, uint32_t R_dn, uint32_t K_dn,
    uint32_t bits, int act_mode, int bf16_dn_round,
    const int8_t *h_xq, const float *h_xsc, int T,
    const int *h_pair_tok, const int *h_pair_slot, const float *h_pair_w, int n_pairs,
    float *h_out_add
) {
    if (T <= 0 || n_pairs <= 0) return 1;
    size_t total_exp_b = (size_t)n_exp_total * exp_stride;

    pthread_mutex_lock(&g_mu);
    ensure_init_locked();
    if (!g_enabled) { pthread_mutex_unlock(&g_mu); return 0; }

    const striped_exp_entry_t *se = find_striped_exp_locked(h_exp_base);
    if (se != NULL) {
        striped_exp_entry_t scopy = *se;
        pthread_mutex_unlock(&g_mu);

        /* Concurrent `EP = scopy.ep_ways` Multi-GPU Dispatch across all GPUs simultaneously! */
        size_t nb_up = K_up / 128u, nb_dn = K_dn / 128u;
        size_t xq_b  = (size_t)T * K_up;
        size_t xsc_b = (size_t)T * nb_up * sizeof(float);
        const int det_per_pair = (n_pairs <= 8192) ? 1 : 0;

        int stack_cnt[8] = {0};
        for (int p = 0; p < n_pairs; p++) {
            uint32_t g = (uint32_t)h_pair_slot[p] / scopy.shard_len;
            if (g < (uint32_t)scopy.ep_ways && scopy.d_shards[g] != NULL) stack_cnt[g]++;
        }

        int active_g[8], n_act_g = 0;
        for (int g = 0; g < scopy.ep_ways; g++) {
            if (stack_cnt[g] <= 0) continue;
            int dev = scopy.devs[g];
            int cg  = stack_cnt[g];
            size_t out_b = det_per_pair
                ? ((size_t)cg * R_dn * sizeof(float))
                : ((size_t)T * R_dn * sizeof(float));
            pthread_mutex_lock(&g_dev_mu[dev]);
            cudaSetDevice(dev);
            cudaStream_t st = g_st[dev];

            size_t hid_b = (size_t)cg * K_dn * sizeof(float);
            size_t zq_b  = (size_t)cg * K_dn;
            size_t zsc_b = (size_t)cg * nb_dn * sizeof(float);
            size_t off_xsc = (xq_b + 15u) & ~(size_t)15u;
            size_t off_pt  = off_xsc + ((xsc_b + 15u) & ~(size_t)15u);
            size_t off_ps  = off_pt  + (((size_t)cg * sizeof(int) + 15u) & ~(size_t)15u);
            size_t off_pw  = off_ps  + (((size_t)cg * sizeof(int) + 15u) & ~(size_t)15u);
            size_t tot_in  = off_pw  + (size_t)cg * sizeof(float);

            int alloc_ok = 1;
            #define ENSURE_EP_BUF(ptr, cap, need, T_el) do { \
                if ((need) > (cap)) { \
                    size_t nb_ = (need) * 2u + 4096u; \
                    T_el *np_ = NULL; \
                    if (cudaMalloc(&np_, nb_) != cudaSuccess) { cudaGetLastError(); alloc_ok = 0; } \
                    else { if (ptr) cudaFree(ptr); (ptr) = np_; (cap) = nb_; } \
                } \
            } while (0)
            ENSURE_EP_BUF(g_dhid[dev],   g_dhid_cap[dev],   hid_b,  float);
            ENSURE_EP_BUF(g_dzq[dev],    g_dzq_cap[dev],    zq_b,   int8_t);
            ENSURE_EP_BUF(g_dzsc[dev],   g_dzsc_cap[dev],   zsc_b,  float);
            ENSURE_EP_BUF(g_dy[dev],     g_dy_cap[dev],     out_b,  float);
            ENSURE_EP_BUF(g_dstage[dev], g_dstage_cap[dev], tot_in, uint8_t);
            #undef ENSURE_EP_BUF

            if (!alloc_ok || !ensure_pinned_bufs_locked(dev, tot_in, out_b)) {
                pthread_mutex_unlock(&g_dev_mu[dev]);
                for (int j = 0; j < n_act_g; j++) {
                    int dj = scopy.devs[active_g[j]];
                    cudaSetDevice(dj);
                    cudaStreamSynchronize(g_st[dj]);
                    pthread_mutex_unlock(&g_dev_mu[dj]);
                }
                return 0;
            }

            memcpy(g_pin_in[dev],           h_xq,  xq_b);
            memcpy(g_pin_in[dev] + off_xsc, h_xsc, xsc_b);
            int   *pt_dst = reinterpret_cast<int *>(g_pin_in[dev] + off_pt);
            int   *ps_dst = reinterpret_cast<int *>(g_pin_in[dev] + off_ps);
            float *pw_dst = reinterpret_cast<float *>(g_pin_in[dev] + off_pw);
            int cur = 0;
            for (int p = 0; p < n_pairs; p++) {
                uint32_t pg = (uint32_t)h_pair_slot[p] / scopy.shard_len;
                if ((int)pg == g) {
                    pt_dst[cur] = h_pair_tok[p];
                    ps_dst[cur] = (int)((uint32_t)h_pair_slot[p] - pg * scopy.shard_len);
                    pw_dst[cur] = h_pair_w[p];
                    cur++;
                }
            }

            cudaMemcpyAsync(g_dstage[dev], g_pin_in[dev], tot_in, cudaMemcpyHostToDevice, st);
            if (!det_per_pair) cudaMemsetAsync(g_dy[dev], 0, out_b, st);
            const int8_t *dxq_u  = reinterpret_cast<const int8_t *>(g_dstage[dev]);
            const float  *dxsc_u = reinterpret_cast<const float *>(g_dstage[dev] + off_xsc);
            const int    *dpt_u  = reinterpret_cast<const int *>(g_dstage[dev] + off_pt);
            const int    *dps_u  = reinterpret_cast<const int *>(g_dstage[dev] + off_ps);
            const float  *dpw_u  = reinterpret_cast<const float *>(g_dstage[dev] + off_pw);

            k_moe_pairs_up<<<dim3(R_up >> 4, (unsigned int)cg), 128, 0, st>>>(
                scopy.d_shards[g], exp_stride, up_tiles_off, (int)R_up, (int)K_up, (int)bits, act_mode,
                dxq_u, dxsc_u, dpt_u, dps_u, g_dhid[dev], cg
            );
            k_moe_pairs_rot_quant<<<dim3((unsigned int)nb_dn, (unsigned int)cg), 128, 0, st>>>(
                scopy.d_shards[g], exp_stride, dn_blob_off, g_dhid[dev], dps_u,
                (int)K_dn, cg, g_dzq[dev], g_dzsc[dev]
            );
            k_moe_pairs_down<<<dim3(R_dn >> 4, (unsigned int)cg), 128, 0, st>>>(
                scopy.d_shards[g], exp_stride, dn_blob_off, (int)R_dn, (int)K_dn, (int)bits, bf16_dn_round,
                g_dzq[dev], g_dzsc[dev], det_per_pair ? NULL : dpt_u, dps_u, dpw_u, g_dy[dev], cg
            );
            cudaMemcpyAsync(g_pin_out[dev], g_dy[dev], out_b, cudaMemcpyDeviceToHost, st);
            active_g[n_act_g++] = g;
        }

        int all_ok = 1;
        size_t n_out_f = (size_t)T * R_dn;
        for (int j = 0; j < n_act_g; j++) {
            int g   = active_g[j];
            int dev = scopy.devs[g];
            cudaSetDevice(dev);
            if (cudaStreamSynchronize(g_st[dev]) != cudaSuccess) {
                cudaGetLastError();
                all_ok = 0;
            } else if (!det_per_pair) {
                const float *po = reinterpret_cast<const float *>(g_pin_out[dev]);
                for (size_t i = 0; i < n_out_f; i++) h_out_add[i] += po[i];
            }
        }
        if (all_ok && det_per_pair) {
            int cur_g[8] = {0};
            for (int p = 0; p < n_pairs; p++) {
                uint32_t g = (uint32_t)h_pair_slot[p] / scopy.shard_len;
                if (g < (uint32_t)scopy.ep_ways && scopy.d_shards[g] != NULL) {
                    int dev = scopy.devs[g];
                    int li  = cur_g[g]++;
                    const float *pv  = reinterpret_cast<const float *>(g_pin_out[dev]) + (size_t)li * R_dn;
                    float       *dst = h_out_add + (size_t)h_pair_tok[p] * R_dn;
                    for (uint32_t d = 0; d < R_dn; d++) dst[d] += pv[d];
                }
            }
        }
        for (int j = 0; j < n_act_g; j++) {
            pthread_mutex_unlock(&g_dev_mu[scopy.devs[active_g[j]]]);
        }
        return all_ok;
    }

    uint32_t idx = ptr_hash(h_exp_base);
    cache_slot_t *slot = NULL;
    for (uint32_t probe = 0; probe < 1024u; probe++) {
        cache_slot_t *s = &g_ht[(idx + probe) & (HT_CAP - 1u)];
        if (s->status == 0) { slot = s; break; }
        if (s->h_tiles == h_exp_base) { slot = s; break; }
    }
    if (!slot || slot->status == -1) { pthread_mutex_unlock(&g_mu); return 0; }

    if (slot->status == 0) {
        size_t floor_b = (total_exp_b >= ((size_t)4 << 30)) ? ((size_t)768 * 1024 * 1024) : ((size_t)1280 * 1024 * 1024);
        int dev_pick = pick_best_fit_gpu_locked(total_exp_b, floor_b);
        int placed = 0;
        if (dev_pick >= 0) {
            cudaSetDevice(dev_pick);
            uint8_t *dt = NULL;
            if (cudaMalloc(&dt, total_exp_b) == cudaSuccess) {
                cudaMemcpy(dt, h_exp_base, total_exp_b, cudaMemcpyHostToDevice);
                release_host_pages(h_exp_base, total_exp_b);
                slot->h_tiles = h_exp_base;
                slot->d_tiles = dt;
                slot->d_scales = NULL;
                slot->dev = dev_pick;
                slot->status = 1;
                placed = 1;
            } else {
                cudaGetLastError();
            }
        }
        if (!placed) {
            slot->h_tiles = h_exp_base;
            slot->status = -1;
            pthread_mutex_unlock(&g_mu);
            return 0;
        }
    }

    int dev = slot->dev;
    const uint8_t *d_tiles_ptr = slot->d_tiles;
    pthread_mutex_unlock(&g_mu);

    pthread_mutex_lock(&g_dev_mu[dev]);
    cudaSetDevice(dev);
    cudaStream_t st = g_st[dev];
    const int MAX_CHUNK_PAIRS = 4096;
    int cap_pairs = n_pairs < MAX_CHUNK_PAIRS ? n_pairs : MAX_CHUNK_PAIRS;
    size_t nb_up = K_up / 128u, nb_dn = K_dn / 128u;
    size_t xq_b   = (size_t)T * K_up;
    size_t xsc_b  = (size_t)T * nb_up * sizeof(float);
    size_t hid_b  = (size_t)cap_pairs * K_dn * sizeof(float);
    size_t zq_b   = (size_t)cap_pairs * K_dn;
    size_t zsc_b  = (size_t)cap_pairs * nb_dn * sizeof(float);
    size_t out_b  = (size_t)T * R_dn * sizeof(float);
    size_t pc_cap = (size_t)cap_pairs;

    #define ENSURE_BUF(ptr, cap, need, T_elem) do { \
        if ((need) > (cap)) { \
            size_t new_b = (need) * 2; \
            T_elem *np_ = NULL; \
            if (cudaMalloc(&np_, new_b) != cudaSuccess) { \
                cudaGetLastError(); \
                pthread_mutex_unlock(&g_dev_mu[dev]); \
                return 0; \
            } \
            if (ptr) cudaFree(ptr); \
            (ptr) = np_; \
            (cap) = new_b; \
        } \
    } while (0)

    ENSURE_BUF(g_dxq[dev],  g_dxq_cap[dev],  xq_b,  int8_t);
    ENSURE_BUF(g_dxsc[dev], g_dxsc_cap[dev], xsc_b, float);
    ENSURE_BUF(g_dhid[dev], g_dhid_cap[dev], hid_b, float);
    ENSURE_BUF(g_dzq[dev],  g_dzq_cap[dev],  zq_b,  int8_t);
    ENSURE_BUF(g_dzsc[dev], g_dzsc_cap[dev], zsc_b, float);
    ENSURE_BUF(g_dy[dev],   g_dy_cap[dev],   out_b, float);
    if (pc_cap > g_dpair_cap[dev]) {
        size_t nc = pc_cap * 2 + 64;
        int *nt = NULL, *ns = NULL; float *nw = NULL;
        if (cudaMalloc(&nt, nc * sizeof(int)) != cudaSuccess ||
            cudaMalloc(&ns, nc * sizeof(int)) != cudaSuccess ||
            cudaMalloc(&nw, nc * sizeof(float)) != cudaSuccess) {
            if (nt) cudaFree(nt);
            if (ns) cudaFree(ns);
            if (nw) cudaFree(nw);
            cudaGetLastError();
            pthread_mutex_unlock(&g_dev_mu[dev]);
            return 0;
        }
        if (g_dptok[dev])  cudaFree(g_dptok[dev]);
        if (g_dpslot[dev]) cudaFree(g_dpslot[dev]);
        if (g_dpw[dev])    cudaFree(g_dpw[dev]);
        g_dptok[dev] = nt; g_dpslot[dev] = ns; g_dpw[dev] = nw;
        g_dpair_cap[dev] = nc;
    }
    #undef ENSURE_BUF

    size_t off_xsc = (xq_b + 15u) & ~(size_t)15u;
    size_t off_out = off_xsc + ((xsc_b + 15u) & ~(size_t)15u);
    size_t off_pt  = off_out + ((out_b + 15u) & ~(size_t)15u);
    size_t off_ps  = off_pt  + (((size_t)n_pairs * sizeof(int) + 15u) & ~(size_t)15u);
    size_t off_pw  = off_ps  + (((size_t)n_pairs * sizeof(int) + 15u) & ~(size_t)15u);
    size_t tot_in  = off_pw  + (size_t)n_pairs * sizeof(float);

    if (n_pairs <= MAX_CHUNK_PAIRS && tot_in <= (8u << 20) && out_b <= (8u << 20) &&
        ensure_pinned_bufs_locked(dev, tot_in, out_b)) {
        if (tot_in > g_dstage_cap[dev]) {
            size_t nb = tot_in * 2u;
            uint8_t *np_ = NULL;
            if (cudaMalloc(&np_, nb) != cudaSuccess) {
                cudaGetLastError();
                pthread_mutex_unlock(&g_dev_mu[dev]);
                return 0;
            }
            if (g_dstage[dev]) cudaFree(g_dstage[dev]);
            g_dstage[dev] = np_;
            g_dstage_cap[dev] = nb;
        }
        memcpy(g_pin_in[dev],            h_xq,        xq_b);
        memcpy(g_pin_in[dev] + off_xsc,  h_xsc,       xsc_b);
        memcpy(g_pin_in[dev] + off_out,  h_out_add,   out_b);
        memcpy(g_pin_in[dev] + off_pt,   h_pair_tok,  (size_t)n_pairs * sizeof(int));
        memcpy(g_pin_in[dev] + off_ps,   h_pair_slot, (size_t)n_pairs * sizeof(int));
        memcpy(g_pin_in[dev] + off_pw,   h_pair_w,    (size_t)n_pairs * sizeof(float));

        /* Collapse 6 pageable H2D locks into 1 single page-locked PCIe DMA burst! */
        cudaMemcpyAsync(g_dstage[dev], g_pin_in[dev], tot_in, cudaMemcpyHostToDevice, st);
        const int8_t *dxq_u  = reinterpret_cast<const int8_t *>(g_dstage[dev]);
        const float  *dxsc_u = reinterpret_cast<const float *>(g_dstage[dev] + off_xsc);
        float        *dout_u = reinterpret_cast<float *>(g_dstage[dev] + off_out);
        const int    *dpt_u  = reinterpret_cast<const int *>(g_dstage[dev] + off_pt);
        const int    *dps_u  = reinterpret_cast<const int *>(g_dstage[dev] + off_ps);
        const float  *dpw_u  = reinterpret_cast<const float *>(g_dstage[dev] + off_pw);

        k_moe_pairs_up<<<dim3(R_up >> 4, n_pairs), 128, 0, st>>>(
            d_tiles_ptr, exp_stride, up_tiles_off, (int)R_up, (int)K_up, (int)bits, act_mode,
            dxq_u, dxsc_u, dpt_u, dps_u, g_dhid[dev], n_pairs
        );
        k_moe_pairs_rot_quant<<<dim3(nb_dn, n_pairs), 128, 0, st>>>(
            d_tiles_ptr, exp_stride, dn_blob_off, g_dhid[dev], dps_u,
            (int)K_dn, n_pairs, g_dzq[dev], g_dzsc[dev]
        );
        k_moe_pairs_down<<<dim3(R_dn >> 4, n_pairs), 128, 0, st>>>(
            d_tiles_ptr, exp_stride, dn_blob_off, (int)R_dn, (int)K_dn, (int)bits, bf16_dn_round,
            g_dzq[dev], g_dzsc[dev], dpt_u, dps_u, dpw_u, dout_u, n_pairs
        );

        cudaMemcpyAsync(g_pin_out[dev], dout_u, out_b, cudaMemcpyDeviceToHost, st);
        if (cudaStreamSynchronize(st) != cudaSuccess) {
            cudaGetLastError();
            pthread_mutex_unlock(&g_dev_mu[dev]);
            return 0;
        }
        memcpy(h_out_add, g_pin_out[dev], out_b);
        pthread_mutex_unlock(&g_dev_mu[dev]);
        return 1;
    }

    cudaMemcpyAsync(g_dxq[dev],  h_xq,      xq_b,  cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(g_dxsc[dev], h_xsc,     xsc_b, cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(g_dy[dev],   h_out_add, out_b, cudaMemcpyHostToDevice, st);

    for (int p0 = 0; p0 < n_pairs; p0 += MAX_CHUNK_PAIRS) {
        int chunk_p = (p0 + MAX_CHUNK_PAIRS <= n_pairs) ? MAX_CHUNK_PAIRS : (n_pairs - p0);
        cudaMemcpyAsync(g_dptok[dev],  h_pair_tok  + p0, (size_t)chunk_p * sizeof(int),   cudaMemcpyHostToDevice, st);
        cudaMemcpyAsync(g_dpslot[dev], h_pair_slot + p0, (size_t)chunk_p * sizeof(int),   cudaMemcpyHostToDevice, st);
        cudaMemcpyAsync(g_dpw[dev],    h_pair_w    + p0, (size_t)chunk_p * sizeof(float), cudaMemcpyHostToDevice, st);

        k_moe_pairs_up<<<dim3(R_up >> 4, chunk_p), 128, 0, st>>>(
            d_tiles_ptr, exp_stride, up_tiles_off, (int)R_up, (int)K_up, (int)bits, act_mode,
            g_dxq[dev], g_dxsc[dev], g_dptok[dev], g_dpslot[dev], g_dhid[dev], chunk_p
        );
        k_moe_pairs_rot_quant<<<dim3(nb_dn, chunk_p), 128, 0, st>>>(
            d_tiles_ptr, exp_stride, dn_blob_off, g_dhid[dev], g_dpslot[dev],
            (int)K_dn, chunk_p, g_dzq[dev], g_dzsc[dev]
        );
        k_moe_pairs_down<<<dim3(R_dn >> 4, chunk_p), 128, 0, st>>>(
            d_tiles_ptr, exp_stride, dn_blob_off, (int)R_dn, (int)K_dn, (int)bits, bf16_dn_round,
            g_dzq[dev], g_dzsc[dev], g_dptok[dev], g_dpslot[dev], g_dpw[dev], g_dy[dev], chunk_p
        );
    }

    cudaMemcpyAsync(h_out_add, g_dy[dev], out_b, cudaMemcpyDeviceToHost, st);
    if (cudaStreamSynchronize(st) != cudaSuccess) {
        cudaGetLastError();
        pthread_mutex_unlock(&g_dev_mu[dev]);
        return 0;
    }
    pthread_mutex_unlock(&g_dev_mu[dev]);
    return 1;
}

/* ============================================================================================================
 * Zero-Copy Device-Pointer CUDA Hadamard-Grouped Linear (`HG4-16R` / `HG2-16R`) for Universal HF Models
 *   dtype_code: 0 = float32, 1 = float16, 2 = bfloat16
 *   Executes directly on PyTorch's active CUDA stream with zero host-device copies and zero weight unpacking.
 * ============================================================================================================ */

__device__ __forceinline__ float d_load_elem(const void *ptr, size_t idx, int dtype_code) {
    if (dtype_code == 2) {
        uint16_t u = __ldg(&reinterpret_cast<const uint16_t *>(ptr)[idx]);
        return __uint_as_float(((uint32_t)u) << 16);
    }
    if (dtype_code == 1) {
        uint16_t h = __ldg(&reinterpret_cast<const uint16_t *>(ptr)[idx]);
        return __half2float(*reinterpret_cast<const __half *>(&h));
    }
    return __ldg(&reinterpret_cast<const float *>(ptr)[idx]);
}

__device__ __forceinline__ void d_store_elem(void *ptr, size_t idx, float val, int dtype_code) {
    if (dtype_code == 2) {
        uint32_t u = __float_as_uint(val);
        if ((u & 0x7FFFFFFFu) < 0x7F800000u) {
            u += 0x7FFFu + ((u >> 16) & 1u);
        }
        reinterpret_cast<uint16_t *>(ptr)[idx] = (uint16_t)(u >> 16);
    } else if (dtype_code == 1) {
        __half h = __float2half(val);
        reinterpret_cast<uint16_t *>(ptr)[idx] = *reinterpret_cast<const uint16_t *>(&h);
    } else {
        reinterpret_cast<float *>(ptr)[idx] = val;
    }
}

__global__ void k_dev_rot_quant(
    const void * __restrict__ d_x, int dtype_code,
    const float * __restrict__ d_pre_diag,
    int T, int K_orig, int K_pad,
    int8_t * __restrict__ X_q, float * __restrict__ X_sc
) {
    int b = blockIdx.x, t = blockIdx.y, tid = threadIdx.x;
    int nb = K_pad >> 7;
    if (b >= nb || t >= T) return;

    __shared__ float s_abs[128];
    __shared__ int32_t s_rot[128];
    __shared__ int32_t s_rmax[128];

    int col = b * 128 + tid;
    float x_val = (col < K_orig) ? d_load_elem(d_x, (size_t)t * (size_t)K_orig + (size_t)col, dtype_code) : 0.0f;
    float val = x_val * __ldg(&d_pre_diag[col]);
    s_abs[tid] = fabsf(val);
    __syncthreads();
    for (int st = 64; st > 0; st >>= 1) {
        if (tid < st && s_abs[tid + st] > s_abs[tid]) s_abs[tid] = s_abs[tid + st];
        __syncthreads();
    }
    float max_abs = s_abs[0];
    if (max_abs < 1e-12f || !isfinite(max_abs)) {
        if (tid == 0) X_sc[(size_t)t * nb + b] = 0.0f;
        X_q[(size_t)t * K_pad + col] = 0;
        return;
    }
    float in_sc = max_abs * (1.0f / 2048.0f);
    s_rot[tid] = (int32_t)rintf(fminf(2048.0f, fmaxf(-2048.0f, val * (2048.0f / max_abs))));
    __syncthreads();
    for (int h = 1; h < 128; h <<= 1) {
        int grp = tid / h, k = tid & (h - 1);
        int i0 = grp * (h << 1) + k, i1 = i0 + h;
        int32_t a = (tid < 64) ? s_rot[i0] : 0;
        int32_t bv = (tid < 64) ? s_rot[i1] : 0;
        __syncthreads();
        if (tid < 64) { s_rot[i0] = a + bv; s_rot[i1] = a - bv; }
        __syncthreads();
    }
    int32_t rv = s_rot[tid];
    s_rmax[tid] = rv < 0 ? -rv : rv;
    __syncthreads();
    for (int st = 64; st > 0; st >>= 1) {
        if (tid < st && s_rmax[tid + st] > s_rmax[tid]) s_rmax[tid] = s_rmax[tid + st];
        __syncthreads();
    }
    int32_t max_rot = s_rmax[0];
    if (max_rot == 0) {
        if (tid == 0) X_sc[(size_t)t * nb + b] = 0.0f;
        X_q[(size_t)t * K_pad + col] = 0;
    } else {
        if (tid == 0) X_sc[(size_t)t * nb + b] = (in_sc * (float)max_rot) * (0.08838834764831845f / 127.0f);
        X_q[(size_t)t * K_pad + col] = (int8_t)rintf(fminf(127.0f, fmaxf(-127.0f, (float)rv * (127.0f / (float)max_rot))));
    }
}

__global__ void k_dev_hg_16r(
    const uint8_t * __restrict__ tiles,
    const uint16_t * __restrict__ scales_fp16,
    const void * __restrict__ d_bias,
    int R_orig, int R_pad, int K_pad, int bits, int dtype_code,
    const int8_t * __restrict__ X_q,
    const float * __restrict__ X_sc,
    void * __restrict__ d_y,
    int T
) {
    int rg = blockIdx.x;
    int t_base = blockIdx.y * 4;
    int n_rg = R_pad >> 4;
    if (rg >= n_rg || t_base >= T) return;

    int tblk = (t_base + 4 <= T) ? 4 : (T - t_base);
    int warp_id = threadIdx.x >> 5;
    int lane    = threadIdx.x & 31;
    int r       = lane & 15;
    int sub     = lane >> 4;
    int nb      = K_pad >> 7;
    size_t bstride = (bits == 8) ? 2048u : ((bits == 2) ? 512u : 1024u);

    const uint8_t  *wt  = tiles + (size_t)rg * (size_t)nb * bstride;
    const uint16_t *wsc = scales_fp16 + (size_t)rg * (size_t)nb * 16;
    int my_lut_u8 = (int)(uint8_t)c_lut16_acc[r];
    const int lut4_pk = 0x7F26DA81;

    float vs[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int b = warp_id; b < nb; b += 8) {
        const uint32_t *wb32 = reinterpret_cast<const uint32_t *>(wt + (size_t)b * bstride);
        float ws = d_fp16_f32(__ldg(&wsc[b * 16 + r]));
        int acc[4] = {0, 0, 0, 0};

        if (bits == 4) {
            if (tblk == 1) {
                const int2 *xp2 = reinterpret_cast<const int2 *>(X_q + (size_t)t_base * K_pad + b * 128);
                int acc0 = 0;
                #pragma unroll
                for (int it = 0; it < 8; it++) {
                    uint32_t pk = __ldg(&wb32[it * 32 + lane]);
                    int s = (it << 1) + sub;
                    int2 xv = __ldg(&xp2[s]);
                    acc0 = d_dp4a(d_lut16_lo(pk, my_lut_u8), xv.x, acc0);
                    acc0 = d_dp4a(d_lut16_hi(pk, my_lut_u8), xv.y, acc0);
                }
                acc[0] = acc0;
            } else {
                #pragma unroll
                for (int it = 0; it < 8; it++) {
                    uint32_t pk = __ldg(&wb32[it * 32 + lane]);
                    int wlo = d_lut16_lo(pk, my_lut_u8);
                    int whi = d_lut16_hi(pk, my_lut_u8);
                    int s = (it << 1) + sub;
                    for (int ti = 0; ti < tblk; ti++) {
                        const int *xp = reinterpret_cast<const int *>(X_q + (size_t)(t_base + ti) * K_pad + b * 128);
                        int2 xv = __ldg(reinterpret_cast<const int2 *>(&xp[2 * s]));
                        acc[ti] = d_dp4a(wlo, xv.x, acc[ti]);
                        acc[ti] = d_dp4a(whi, xv.y, acc[ti]);
                    }
                }
            }
        } else if (bits == 8) {
            #pragma unroll
            for (int it = 0; it < 16; it++) {
                int w8 = (int)(__ldg(&wb32[it * 32 + lane]) ^ 0x80808080u);
                int s = (it << 1) + sub;
                for (int ti = 0; ti < tblk; ti++) {
                    const int *xp = reinterpret_cast<const int *>(X_q + (size_t)(t_base + ti) * K_pad + b * 128);
                    acc[ti] = d_dp4a(w8, __ldg(&xp[s]), acc[ti]);
                }
            }
        } else {
            #pragma unroll
            for (int it = 0; it < 4; it++) {
                uint32_t pk = __ldg(&wb32[it * 32 + lane]);
                int w0 = d_lut4_crumb(pk, 0, lut4_pk);
                int w1 = d_lut4_crumb(pk, 2, lut4_pk);
                int w2 = d_lut4_crumb(pk, 4, lut4_pk);
                int w3 = d_lut4_crumb(pk, 6, lut4_pk);
                int s = (it << 1) + sub;
                for (int ti = 0; ti < tblk; ti++) {
                    const int *xp = reinterpret_cast<const int *>(X_q + (size_t)(t_base + ti) * K_pad + b * 128);
                            int4 xv = __ldg(reinterpret_cast<const int4 *>(&xp[4 * s]));
                            acc[ti] = d_dp4a(w0, xv.x, acc[ti]);
                            acc[ti] = d_dp4a(w1, xv.y, acc[ti]);
                            acc[ti] = d_dp4a(w2, xv.z, acc[ti]);
                            acc[ti] = d_dp4a(w3, xv.w, acc[ti]);
                }
            }
        }

        for (int ti = 0; ti < tblk; ti++) {
            int sum32 = acc[ti] + d_shfl_xor_16(acc[ti]);
            if (sub == 0) vs[ti] += (float)sum32 * (ws * X_sc[(size_t)(t_base + ti) * nb + b]);
        }
    }

    __shared__ float smem[8][4][16];
    if (sub == 0) {
        for (int ti = 0; ti < tblk; ti++) smem[warp_id][ti][r] = vs[ti];
    }
    __syncthreads();

    if (warp_id == 0 && sub == 0) {
        int out_r = rg * 16 + r;
        if (out_r < R_orig) {
            float b_add = d_bias ? d_load_elem(d_bias, (size_t)out_r, dtype_code) : 0.0f;
            for (int ti = 0; ti < tblk; ti++) {
                float tot = (smem[0][ti][r] + smem[1][ti][r] + smem[2][ti][r] + smem[3][ti][r]) +
                            (smem[4][ti][r] + smem[5][ti][r] + smem[6][ti][r] + smem[7][ti][r]) + b_add;
                d_store_elem(d_y, (size_t)(t_base + ti) * (size_t)R_orig + (size_t)out_r, tot, dtype_code);
            }
        }
    }
}

/*
 * Wide 32-Token Register-Tiled `HG4/HG2` Kernel (`k_dev_hg_16r_wide32`):
 *   Amortizes every VRAM weight tile read across up to 32 clubbed/prefill tokens simultaneously
 *   (8x less HBM weight traffic than `tblk=4`!) while preserving the exact same FP32 warp reduction
 *   tree order as `k_dev_hg_16r` so multi-user clubbed outputs match solo (`T=1`) bit-for-bit!
 */
__global__ void k_dev_hg_16r_wide32(
    const uint8_t * __restrict__ tiles,
    const uint16_t * __restrict__ scales_fp16,
    const void * __restrict__ d_bias,
    int R_orig, int R_pad, int K_pad, int bits, int dtype_code,
    const int8_t * __restrict__ X_q,
    const float * __restrict__ X_sc,
    void * __restrict__ d_y,
    int T
) {
    int rg = blockIdx.x;
    int t_base = blockIdx.y * 32;
    int n_rg = R_pad >> 4;
    if (rg >= n_rg || t_base >= T) return;

    int tblk = (t_base + 32 <= T) ? 32 : (T - t_base);
    int warp_id = threadIdx.x >> 5;
    int lane    = threadIdx.x & 31;
    int r       = lane & 15;
    int sub     = lane >> 4;
    int nb      = K_pad >> 7;
    size_t bstride = (bits == 8) ? 2048u : ((bits == 2) ? 512u : 1024u);

    const uint8_t  *wt  = tiles + (size_t)rg * (size_t)nb * bstride;
    const uint16_t *wsc = scales_fp16 + (size_t)rg * (size_t)nb * 16;
    int my_lut_u8 = (int)(uint8_t)c_lut16_acc[r];
    const int lut4_pk = 0x7F26DA81;

    float vs[32];
    #pragma unroll
    for (int i = 0; i < 32; i++) vs[i] = 0.0f;

    for (int b = warp_id; b < nb; b += 8) {
                const uint32_t *wb32 = reinterpret_cast<const uint32_t *>(wt + (size_t)b * bstride);
                float ws = d_fp16_f32(__ldg(&wsc[b * 16 + r]));

                if (bits == 4) {
                    int wlo[8], whi[8];
                    #pragma unroll
                    for (int it = 0; it < 8; it++) {
                        uint32_t pk = __ldg(&wb32[it * 32 + lane]);
                        wlo[it] = d_lut16_lo(pk, my_lut_u8);
                        whi[it] = d_lut16_hi(pk, my_lut_u8);
                    }
                    for (int half_b = 0; half_b < tblk; half_b += 16) {
                        int h_lim = tblk - half_b;
                        if (h_lim > 16) h_lim = 16;
                        int acc[16] = {0};
                        for (int ti = 0; ti < h_lim; ti++) {
                            const int *xp = reinterpret_cast<const int *>(X_q + (size_t)(t_base + half_b + ti) * K_pad + b * 128);
                            int a = 0;
                            #pragma unroll
                            for (int it = 0; it < 8; it++) {
                                int s = (it << 1) + sub;
                                int2 xv = __ldg(reinterpret_cast<const int2 *>(&xp[2 * s]));
                                a = d_dp4a(wlo[it], xv.x, a);
                                a = d_dp4a(whi[it], xv.y, a);
                            }
                            acc[ti] = a;
                        }
                        for (int ti = 0; ti < h_lim; ti++) {
                            int sum32 = acc[ti] + d_shfl_xor_16(acc[ti]);
                            if (sub == 0) {
                                vs[half_b + ti] += (float)sum32 * (ws * X_sc[(size_t)(t_base + half_b + ti) * nb + b]);
                            }
                        }
                    }
                } else if (bits == 8) {
                    int w8[16];
                    #pragma unroll
                    for (int it = 0; it < 16; it++) {
                        w8[it] = (int)(__ldg(&wb32[it * 32 + lane]) ^ 0x80808080u);
                    }
                    for (int half_b = 0; half_b < tblk; half_b += 16) {
                        int h_lim = tblk - half_b;
                        if (h_lim > 16) h_lim = 16;
                        int acc[16] = {0};
                        for (int ti = 0; ti < h_lim; ti++) {
                            const int *xp = reinterpret_cast<const int *>(X_q + (size_t)(t_base + half_b + ti) * K_pad + b * 128);
                            int a = 0;
                            #pragma unroll
                            for (int it = 0; it < 16; it++) {
                                int s = (it << 1) + sub;
                                a = d_dp4a(w8[it], __ldg(&xp[s]), a);
                            }
                            acc[ti] = a;
                        }
                        for (int ti = 0; ti < h_lim; ti++) {
                            int sum32 = acc[ti] + d_shfl_xor_16(acc[ti]);
                            if (sub == 0) {
                                vs[half_b + ti] += (float)sum32 * (ws * X_sc[(size_t)(t_base + half_b + ti) * nb + b]);
                            }
                        }
                    }
                } else {
                    int w2b[16];
                    #pragma unroll
                    for (int it = 0; it < 4; it++) {
                        uint32_t pk = __ldg(&wb32[it * 32 + lane]);
                        w2b[it * 4 + 0] = d_lut4_crumb(pk, 0, lut4_pk);
                        w2b[it * 4 + 1] = d_lut4_crumb(pk, 2, lut4_pk);
                        w2b[it * 4 + 2] = d_lut4_crumb(pk, 4, lut4_pk);
                        w2b[it * 4 + 3] = d_lut4_crumb(pk, 6, lut4_pk);
                    }
                    for (int half_b = 0; half_b < tblk; half_b += 16) {
                        int h_lim = tblk - half_b;
                        if (h_lim > 16) h_lim = 16;
                        int acc[16] = {0};
                        for (int ti = 0; ti < h_lim; ti++) {
                            const int *xp = reinterpret_cast<const int *>(X_q + (size_t)(t_base + half_b + ti) * K_pad + b * 128);
                            int a = 0;
                            #pragma unroll
                            for (int it = 0; it < 4; it++) {
                                int s = (it << 1) + sub;
                                int4 xv = __ldg(reinterpret_cast<const int4 *>(&xp[4 * s]));
                                a = d_dp4a(w2b[it * 4 + 0], xv.x, a);
                                a = d_dp4a(w2b[it * 4 + 1], xv.y, a);
                                a = d_dp4a(w2b[it * 4 + 2], xv.z, a);
                                a = d_dp4a(w2b[it * 4 + 3], xv.w, a);
                            }
                            acc[ti] = a;
                        }
                        for (int ti = 0; ti < h_lim; ti++) {
                            int sum32 = acc[ti] + d_shfl_xor_16(acc[ti]);
                            if (sub == 0) {
                                vs[half_b + ti] += (float)sum32 * (ws * X_sc[(size_t)(t_base + half_b + ti) * nb + b]);
                            }
                        }
                    }
                }
    }

    __shared__ float smem[8][32][16];
    if (sub == 0) {
                for (int ti = 0; ti < tblk; ti++) smem[warp_id][ti][r] = vs[ti];
    }
    __syncthreads();

    int out_r_base = rg * 16;
    for (int idx = (int)threadIdx.x; idx < tblk * 16; idx += 256) {
                int ti = idx >> 4;
                int rr = idx & 15;
                int out_r = out_r_base + rr;
                if (out_r < R_orig) {
                    float b_add = d_bias ? d_load_elem(d_bias, (size_t)out_r, dtype_code) : 0.0f;
                    float tot = (smem[0][ti][rr] + smem[1][ti][rr] + smem[2][ti][rr] + smem[3][ti][rr]) +
                                (smem[4][ti][rr] + smem[5][ti][rr] + smem[6][ti][rr] + smem[7][ti][rr]) + b_add;
                    d_store_elem(d_y, (size_t)(t_base + ti) * (size_t)R_orig + (size_t)out_r, tot, dtype_code);
                }
    }
}

/*
 * Ampere/Ada INT8 Tensor-Core `HG4/HG8/HG2-16R` Kernel (`k_dev_hg_16r_imma64` — Zero-Spill `64 x 128 x 128` Tile!):
 *   - `128` threads (`4` warps): `w_m = wid >> 1` (`0..1` -> `32` rows = `2 x m16`), `w_n = wid & 1` (`0..1` -> `64` tokens = `8 x n8`).
 *   - `__launch_bounds__(128, 2)` grants up to `255` registers/thread -> `0` bytes local-memory spill!
 *   - Each warp issues `64` `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32` instructions per Hadamard block!
 */
#if !defined(__HIP_PLATFORM_AMD__)
__global__ __launch_bounds__(128, 2) void k_dev_hg_16r_imma64(
    const uint8_t * __restrict__ tiles,
    const uint16_t * __restrict__ scales_fp16,
    const void * __restrict__ d_bias,
    int R_orig, int R_pad, int K_pad, int bits, int dtype_code,
    const int8_t * __restrict__ X_q,
    const float * __restrict__ X_sc,
    void * __restrict__ d_y,
    int T
) {
#if __CUDA_ARCH__ >= 800
    int rg_base = blockIdx.x * 4;
    int t_base  = blockIdx.y * 128;
    int n_rg    = R_pad >> 4;
    if (rg_base >= n_rg || t_base >= T) return;

    int tid     = threadIdx.x;       /* 0..127 */
    int warp_id = tid >> 5;          /* 0..3 */
    int lane    = tid & 31;          /* 0..31 */
    int r       = lane & 15;         /* 0..15 */
    int sub     = lane >> 4;         /* 0..1 */
    int gid     = lane >> 2;         /* 0..7 */
    int tid4    = lane & 3;          /* 0..3 */
    int w_m     = warp_id >> 1;      /* 0..1 -> 32 rows (`2 x m16`) */
    int w_n     = warp_id & 1;       /* 0..1 -> 64 tokens (`8 x n8`) */
    int nb      = K_pad >> 7;
    size_t bstride = (bits == 8) ? 2048u : ((bits == 2) ? 512u : 1024u);

    int my_rg = rg_base + warp_id;   /* 4 warps decode 4 `16R` panels (`64` rows) */
    int my_lut_u8 = (int)(uint8_t)c_lut16_acc[r];
    const int lut4_pk = 0x7F26DA81;

    __shared__ uint32_t sm_W[64][33];
    __shared__ uint32_t sm_X[128][33];
    __shared__ float    sm_ws[64];
    __shared__ float    sm_xs[128];

    float f_acc[2][8][4];
    #pragma unroll
    for (int mt = 0; mt < 2; mt++)
        #pragma unroll
        for (int nt = 0; nt < 8; nt++) {
            f_acc[mt][nt][0] = 0.0f; f_acc[mt][nt][1] = 0.0f;
            f_acc[mt][nt][2] = 0.0f; f_acc[mt][nt][3] = 0.0f;
        }

    for (int b = 0; b < nb; b++) {
        int w_row = warp_id * 16 + r;
        if (my_rg < n_rg) {
            const uint32_t *wb32 = reinterpret_cast<const uint32_t *>(
                tiles + ((size_t)my_rg * (size_t)nb + (size_t)b) * bstride
            );
            const uint16_t *wsc = scales_fp16 + ((size_t)my_rg * (size_t)nb + (size_t)b) * 16;
            if (sub == 0) sm_ws[w_row] = d_fp16_f32(__ldg(&wsc[r]));
            if (bits == 4) {
                #pragma unroll
                for (int it = 0; it < 8; it++) {
                    uint32_t pk = __ldg(&wb32[it * 32 + lane]);
                    int s = (it << 1) + sub;
                    sm_W[w_row][2 * s + 0] = (uint32_t)d_lut16_lo(pk, my_lut_u8);
                    sm_W[w_row][2 * s + 1] = (uint32_t)d_lut16_hi(pk, my_lut_u8);
                }
            } else if (bits == 8) {
                #pragma unroll
                for (int it = 0; it < 16; it++) {
                    int s = (it << 1) + sub;
                    sm_W[w_row][s] = __ldg(&wb32[it * 32 + lane]) ^ 0x80808080u;
                }
            } else {
                #pragma unroll
                for (int it = 0; it < 4; it++) {
                    uint32_t pk = __ldg(&wb32[it * 32 + lane]);
                    int s = (it << 1) + sub;
                    sm_W[w_row][4 * s + 0] = (uint32_t)d_lut4_crumb(pk, 0, lut4_pk);
                    sm_W[w_row][4 * s + 1] = (uint32_t)d_lut4_crumb(pk, 2, lut4_pk);
                    sm_W[w_row][4 * s + 2] = (uint32_t)d_lut4_crumb(pk, 4, lut4_pk);
                    sm_W[w_row][4 * s + 3] = (uint32_t)d_lut4_crumb(pk, 6, lut4_pk);
                }
            }
        } else {
            if (sub == 0) sm_ws[w_row] = 0.0f;
            #pragma unroll
            for (int it = 0; it < 16; it++) sm_W[w_row][(it << 1) + sub] = 0u;
        }

        /* Cooperative vectorized load of `128` activation rows (`8` `int4`s per thread across `128` threads) */
        #pragma unroll
        for (int ld = 0; ld < 8; ld++) {
            int idx = tid + ld * 128; /* 0..1023 -> 128 tokens x 8 int4s */
            int ti  = idx >> 3;
            int c4  = (idx & 7) << 2;
            int gt  = t_base + ti;
            if (gt < T) {
                int4 xv = __ldg(reinterpret_cast<const int4 *>(X_q + (size_t)gt * K_pad + b * 128 + c4 * 4));
                sm_X[ti][c4 + 0] = (uint32_t)xv.x;
                sm_X[ti][c4 + 1] = (uint32_t)xv.y;
                sm_X[ti][c4 + 2] = (uint32_t)xv.z;
                sm_X[ti][c4 + 3] = (uint32_t)xv.w;
            } else {
                sm_X[ti][c4 + 0] = 0u; sm_X[ti][c4 + 1] = 0u;
                sm_X[ti][c4 + 2] = 0u; sm_X[ti][c4 + 3] = 0u;
            }
        }
        {
            int gt = t_base + tid;
            sm_xs[tid] = (gt < T) ? X_sc[(size_t)gt * nb + b] : 0.0f;
        }
        __syncthreads();

        int c_acc[2][8][4];
        #pragma unroll
        for (int mt = 0; mt < 2; mt++)
            #pragma unroll
            for (int nt = 0; nt < 8; nt++) {
                c_acc[mt][nt][0] = 0; c_acc[mt][nt][1] = 0;
                c_acc[mt][nt][2] = 0; c_acc[mt][nt][3] = 0;
            }

        #pragma unroll
        for (int ks = 0; ks < 4; ks++) {
            int kc = ks * 8;
            uint32_t a0_0 = sm_W[(w_m * 2 + 0) * 16 + gid][kc + tid4];
            uint32_t a1_0 = sm_W[(w_m * 2 + 0) * 16 + gid + 8][kc + tid4];
            uint32_t a2_0 = sm_W[(w_m * 2 + 0) * 16 + gid][kc + 4 + tid4];
            uint32_t a3_0 = sm_W[(w_m * 2 + 0) * 16 + gid + 8][kc + 4 + tid4];

            uint32_t a0_1 = sm_W[(w_m * 2 + 1) * 16 + gid][kc + tid4];
            uint32_t a1_1 = sm_W[(w_m * 2 + 1) * 16 + gid + 8][kc + tid4];
            uint32_t a2_1 = sm_W[(w_m * 2 + 1) * 16 + gid][kc + 4 + tid4];
            uint32_t a3_1 = sm_W[(w_m * 2 + 1) * 16 + gid + 8][kc + 4 + tid4];

            #pragma unroll
            for (int nt = 0; nt < 8; nt++) {
                int tr = w_n * 64 + nt * 8 + gid;
                uint32_t b0 = sm_X[tr][kc + tid4];
                uint32_t b1 = sm_X[tr][kc + 4 + tid4];
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=r"(c_acc[0][nt][0]), "=r"(c_acc[0][nt][1]), "=r"(c_acc[0][nt][2]), "=r"(c_acc[0][nt][3])
                    : "r"(a0_0), "r"(a1_0), "r"(a2_0), "r"(a3_0),
                      "r"(b0), "r"(b1),
                      "r"(c_acc[0][nt][0]), "r"(c_acc[0][nt][1]), "r"(c_acc[0][nt][2]), "r"(c_acc[0][nt][3])
                );
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=r"(c_acc[1][nt][0]), "=r"(c_acc[1][nt][1]), "=r"(c_acc[1][nt][2]), "=r"(c_acc[1][nt][3])
                    : "r"(a0_1), "r"(a1_1), "r"(a2_1), "r"(a3_1),
                      "r"(b0), "r"(b1),
                      "r"(c_acc[1][nt][0]), "r"(c_acc[1][nt][1]), "r"(c_acc[1][nt][2]), "r"(c_acc[1][nt][3])
                );
            }
        }

        #pragma unroll
        for (int mt = 0; mt < 2; mt++) {
            int wr0 = (w_m * 2 + mt) * 16 + gid;
            float ws0 = sm_ws[wr0];
            float ws1 = sm_ws[wr0 + 8];
            #pragma unroll
            for (int nt = 0; nt < 8; nt++) {
                int tb = w_n * 64 + nt * 8 + 2 * tid4;
                float xs0 = sm_xs[tb + 0];
                float xs1 = sm_xs[tb + 1];
                float v0 = __int_as_float(c_acc[mt][nt][0] + 0x4B400000) - 12582912.0f;
                float v1 = __int_as_float(c_acc[mt][nt][1] + 0x4B400000) - 12582912.0f;
                float v2 = __int_as_float(c_acc[mt][nt][2] + 0x4B400000) - 12582912.0f;
                float v3 = __int_as_float(c_acc[mt][nt][3] + 0x4B400000) - 12582912.0f;
                f_acc[mt][nt][0] += v0 * (ws0 * xs0);
                f_acc[mt][nt][1] += v1 * (ws0 * xs1);
                f_acc[mt][nt][2] += v2 * (ws1 * xs0);
                f_acc[mt][nt][3] += v3 * (ws1 * xs1);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int mt = 0; mt < 2; mt++) {
        int out_r0 = (rg_base + w_m * 2 + mt) * 16 + gid;
        int out_r1 = out_r0 + 8;
        float b0_add = (d_bias && out_r0 < R_orig) ? d_load_elem(d_bias, (size_t)out_r0, dtype_code) : 0.0f;
        float b1_add = (d_bias && out_r1 < R_orig) ? d_load_elem(d_bias, (size_t)out_r1, dtype_code) : 0.0f;
        #pragma unroll
        for (int nt = 0; nt < 8; nt++) {
            int gt0 = t_base + w_n * 64 + nt * 8 + 2 * tid4 + 0;
            int gt1 = gt0 + 1;
            if (out_r0 < R_orig) {
                if (gt0 < T) d_store_elem(d_y, (size_t)gt0 * (size_t)R_orig + (size_t)out_r0, f_acc[mt][nt][0] + b0_add, dtype_code);
                if (gt1 < T) d_store_elem(d_y, (size_t)gt1 * (size_t)R_orig + (size_t)out_r0, f_acc[mt][nt][1] + b0_add, dtype_code);
            }
            if (out_r1 < R_orig) {
                if (gt0 < T) d_store_elem(d_y, (size_t)gt0 * (size_t)R_orig + (size_t)out_r1, f_acc[mt][nt][2] + b1_add, dtype_code);
                if (gt1 < T) d_store_elem(d_y, (size_t)gt1 * (size_t)R_orig + (size_t)out_r1, f_acc[mt][nt][3] + b1_add, dtype_code);
            }
        }
    }
#else
    (void)tiles; (void)scales_fp16; (void)d_bias; (void)R_orig; (void)R_pad; (void)K_pad;
    (void)bits; (void)dtype_code; (void)X_q; (void)X_sc; (void)d_y; (void)T;
#endif
}
#endif

static inline void launch_dev_hg_16r(
    const uint8_t *d_tiles, const uint16_t *d_scales, const void *d_bias,
    int R_orig, int R_pad, int K_pad, int bits, int dtype_code,
    const int8_t *d_xq, const float *d_xsc, void *d_y, int T, cudaStream_t st
) {
#if !defined(__HIP_PLATFORM_AMD__)
    if (T >= 48) {
        int n_rg4   = ((R_pad >> 4) + 3) >> 2;
        int n_tb128 = (T + 127) >> 7;
        k_dev_hg_16r_imma64<<<dim3((unsigned int)n_rg4, (unsigned int)n_tb128), 128, 0, st>>>(
            d_tiles, d_scales, d_bias, R_orig, R_pad, K_pad, bits, dtype_code, d_xq, d_xsc, d_y, T
        );
        return;
    }
#endif
    if (T >= 12) {
                k_dev_hg_16r_wide32<<<dim3((unsigned int)(R_pad >> 4), (unsigned int)((T + 31) >> 5)), 256, 0, st>>>(
                    d_tiles, d_scales, d_bias, R_orig, R_pad, K_pad, bits, dtype_code, d_xq, d_xsc, d_y, T
                );
    } else {
                k_dev_hg_16r<<<dim3((unsigned int)(R_pad >> 4), (unsigned int)((T + 3) >> 2)), 256, 0, st>>>(
                    d_tiles, d_scales, d_bias, R_orig, R_pad, K_pad, bits, dtype_code, d_xq, d_xsc, d_y, T
                );
    }
}

static int g_lut_ready[8] = {0, 0, 0, 0, 0, 0, 0, 0};
static cudaStream_t g_last_py_st[8] = {0, 0, 0, 0, 0, 0, 0, 0};
static int g_has_last_py_st[8] = {0, 0, 0, 0, 0, 0, 0, 0};

extern "C" int hg_cuda_device_linear(
    int dev, uint64_t stream_u64, int dtype_code,
    const void *d_x, const float *d_pre_diag,
    const uint8_t *d_tiles, const uint16_t *d_scales,
    const void *d_bias, void *d_y,
    int T, int R_orig, int K_orig, int R_pad, int K_pad, int bits
) {
    if (dev < 0 || dev >= 8 || T <= 0 || R_orig <= 0 || K_orig <= 0) return 0;
    if ((R_pad & 15) != 0 || (K_pad & 127) != 0 || (bits != 4 && bits != 2 && bits != 8)) return 0;

    pthread_mutex_lock(&g_mu);
    ensure_init_locked();
    if (!g_lut_ready[dev]) {
        static const int8_t lut16[16] = {-127,-96,-75,-58,-44,-31,-18,-6,6,18,31,44,58,75,96,127};
        if (cudaSetDevice(dev) == cudaSuccess && cudaMemcpyToSymbol(c_lut16_acc, lut16, 16) == cudaSuccess) {
            g_lut_ready[dev] = 1;
        } else {
            cudaGetLastError();
            pthread_mutex_unlock(&g_mu);
            return 0;
        }
    }
    pthread_mutex_unlock(&g_mu);

    pthread_mutex_lock(&g_dev_mu[dev]);
    if (cudaSetDevice(dev) != cudaSuccess) {
        cudaGetLastError();
        pthread_mutex_unlock(&g_dev_mu[dev]);
        return 0;
    }
    cudaStream_t st = (cudaStream_t)(uintptr_t)stream_u64;
    if (g_has_last_py_st[dev] && g_last_py_st[dev] != st) {
        cudaStreamSynchronize(g_last_py_st[dev]);
    }
    g_last_py_st[dev] = st;
    g_has_last_py_st[dev] = 1;

    size_t nb = (size_t)(K_pad >> 7);
    size_t xq_b = (size_t)T * (size_t)K_pad;
    size_t xsc_b = (size_t)T * nb * sizeof(float);

    if (xq_b > g_dxq_cap[dev]) {
        size_t new_b = xq_b * 2;
        int8_t *np_ = NULL;
        if (cudaMalloc(&np_, new_b) != cudaSuccess) {
            cudaGetLastError();
            pthread_mutex_unlock(&g_dev_mu[dev]);
            return 0;
        }
        if (g_dxq[dev]) cudaFree(g_dxq[dev]);
        g_dxq[dev] = np_;
        g_dxq_cap[dev] = new_b;
    }
    if (xsc_b > g_dxsc_cap[dev]) {
        size_t new_b = xsc_b * 2;
        float *np_ = NULL;
        if (cudaMalloc(&np_, new_b) != cudaSuccess) {
            cudaGetLastError();
            pthread_mutex_unlock(&g_dev_mu[dev]);
            return 0;
        }
        if (g_dxsc[dev]) cudaFree(g_dxsc[dev]);
        g_dxsc[dev] = np_;
        g_dxsc_cap[dev] = new_b;
    }

    k_dev_rot_quant<<<dim3((unsigned int)nb, (unsigned int)T), 128, 0, st>>>(
        d_x, dtype_code, d_pre_diag, T, K_orig, K_pad, g_dxq[dev], g_dxsc[dev]
    );
    launch_dev_hg_16r(
        d_tiles, d_scales, d_bias, R_orig, R_pad, K_pad, bits, dtype_code,
        g_dxq[dev], g_dxsc[dev], d_y, T, st
    );
    cudaError_t err = cudaGetLastError();
    pthread_mutex_unlock(&g_dev_mu[dev]);
    if (err != cudaSuccess) {
        return 0;
    }
    return 1;
}

/* ============================================================================================================
 * Pure-CUDA Fast `HG4-16R` / `HG2-16R` Matrix Packer (`hg_cuda_pack_matrix`) — Zero PyTorch Dependency!
 *   Converts FP32 `[r_pad, k_pad]` matrix -> canonical `sc_16r` + `pk_16r` ~30x faster than CPU NumPy.
 * ============================================================================================================ */

__global__ void k_pack_hg_rows(
    const float * __restrict__ d_w,
    const float * __restrict__ d_pre_diag,
    int r_chunk, int k_pad, int bits,
    uint16_t * __restrict__ d_sc_rm,
    uint8_t * __restrict__ d_idx_rm
) {
    int b = blockIdx.x;
    int r = blockIdx.y;
    int tid = threadIdx.x; /* 0..127 */
    int nb = k_pad >> 7;
    if (b >= nb || r >= r_chunk) return;

    __shared__ float s_v[128];
    __shared__ float s_red[128];

    float pd = __ldg(&d_pre_diag[b * 128 + tid]);
    float inv_pd = (fabsf(pd) > 1e-20f) ? (1.0f / pd) : 1.0f;
    s_v[tid] = __ldg(&d_w[(size_t)r * (size_t)k_pad + b * 128 + tid]) * inv_pd;
    __syncthreads();

    for (int h = 1; h < 128; h <<= 1) {
        int grp = tid / h, k = tid & (h - 1);
        int i0 = grp * (h << 1) + k, i1 = i0 + h;
        float a = (tid < 64) ? s_v[i0] : 0.0f;
        float bv = (tid < 64) ? s_v[i1] : 0.0f;
        __syncthreads();
        if (tid < 64) { s_v[i0] = a + bv; s_v[i1] = a - bv; }
        __syncthreads();
    }
    float rot = s_v[tid] * 0.08838834764831845f;
    s_red[tid] = rot * rot;
    __syncthreads();
    for (int st = 64; st > 0; st >>= 1) {
        if (tid < st) s_red[tid] += s_red[tid + st];
        __syncthreads();
    }
    float rms = sqrtf(s_red[0] * (1.0f / 128.0f) + 1e-20f);
    float base_sc = rms * ((bits == 4) ? (2.7326f / 127.0f) : (1.5104f / 127.0f));

    const float mults[5] = {0.86f, 0.93f, 1.00f, 1.07f, 1.14f};
    const float lut16_f[16] = {-127.f,-96.f,-75.f,-58.f,-44.f,-31.f,-18.f,-6.f,6.f,18.f,31.f,44.f,58.f,75.f,96.f,127.f};
    const float mids16_f[15] = {-111.5f,-85.5f,-66.5f,-51.f,-37.5f,-24.5f,-12.f,0.f,12.f,24.5f,37.5f,51.f,66.5f,85.5f,111.5f};
    const float lut4_f[4] = {-127.f, -38.f, 38.f, 127.f};

    float best_mse = 1e38f;
    uint16_t best_sc_h = 0;
    uint8_t best_q = 0;

    for (int mi = 0; mi < 5; mi++) {
        float cand = base_sc * mults[mi];
        float ac = fabsf(cand);
        if (ac > 0.0f && ac < 6.11e-5f) cand = (cand < 0.0f ? -6.11e-5f : 6.11e-5f);
        if (cand > 65504.0f) cand = 65504.0f;
        if (cand < -65504.0f) cand = -65504.0f;
        __half ch = __float2half(cand);
        uint16_t cu16 = *reinterpret_cast<const uint16_t *>(&ch);
        float cf32 = __half2float(ch);
        float inv_sc = (cf32 > 0.0f) ? (1.0f / cf32) : 0.0f;
        float scaled = rot * inv_sc;
        uint8_t qi = 0;
        float qv = 0.0f;
        if (bits == 4) {
            #pragma unroll
            for (int m = 0; m < 15; m++) {
                if (scaled > mids16_f[m]) qi = (uint8_t)(m + 1);
            }
            qv = lut16_f[qi] * cf32;
        } else {
            if (scaled > 82.5f) qi = 3;
            else if (scaled > 0.0f) qi = 2;
            else if (scaled > -82.5f) qi = 1;
            else qi = 0;
            qv = lut4_f[qi] * cf32;
        }
        float diff = rot - qv;
        s_red[tid] = diff * diff;
        __syncthreads();
        for (int st = 64; st > 0; st >>= 1) {
            if (tid < st) s_red[tid] += s_red[tid + st];
            __syncthreads();
        }
        if (s_red[0] < best_mse) {
            best_mse = s_red[0];
            best_sc_h = cu16;
            best_q = qi;
        }
        __syncthreads();
    }

    if (tid == 0) {
        d_sc_rm[(size_t)r * nb + b] = best_sc_h;
    }
    d_idx_rm[((size_t)r * nb + b) * 128u + tid] = best_q;
}

extern "C" int hg_cuda_pack_matrix(
    const float *h_w_pad, const float *h_pre_diag,
    int r_pad, int k_pad, int bits,
    uint16_t *h_out_sc_rm, uint8_t *h_out_idx_rm
) {
    if (!h_w_pad || !h_pre_diag || !h_out_sc_rm || !h_out_idx_rm) return 0;
    if ((r_pad & 15) != 0 || (k_pad & 127) != 0 || (bits != 4 && bits != 2)) return 0;

    pthread_mutex_lock(&g_mu);
    ensure_init_locked();
    if (!g_enabled || g_n_gpus <= 0) {
        pthread_mutex_unlock(&g_mu);
        return 0;
    }
    int dev = g_gpus[0];
    pthread_mutex_unlock(&g_mu);

    pthread_mutex_lock(&g_dev_mu[dev]);
    if (cudaSetDevice(dev) != cudaSuccess) {
        cudaGetLastError();
        pthread_mutex_unlock(&g_dev_mu[dev]);
        return 0;
    }
    int nb = k_pad >> 7;
    int max_chunk = 4096;
    if (r_pad < max_chunk) max_chunk = r_pad;

    float *d_w = NULL, *d_pd = NULL;
    uint16_t *d_sc = NULL;
    uint8_t *d_idx = NULL;
    int ok = 0;
    if (cudaMalloc(&d_w, (size_t)max_chunk * (size_t)k_pad * sizeof(float)) == cudaSuccess &&
        cudaMalloc(&d_pd, (size_t)k_pad * sizeof(float)) == cudaSuccess &&
        cudaMalloc(&d_sc, (size_t)max_chunk * (size_t)nb * sizeof(uint16_t)) == cudaSuccess &&
        cudaMalloc(&d_idx, (size_t)max_chunk * (size_t)k_pad * sizeof(uint8_t)) == cudaSuccess) {
        cudaMemcpy(d_pd, h_pre_diag, (size_t)k_pad * sizeof(float), cudaMemcpyHostToDevice);
        ok = 1;
        for (int r0 = 0; r0 < r_pad; r0 += max_chunk) {
            int rc = (r0 + max_chunk <= r_pad) ? max_chunk : (r_pad - r0);
            cudaMemcpy(d_w, h_w_pad + (size_t)r0 * (size_t)k_pad, (size_t)rc * (size_t)k_pad * sizeof(float), cudaMemcpyHostToDevice);
            k_pack_hg_rows<<<dim3((unsigned int)nb, (unsigned int)rc), 128>>>(d_w, d_pd, rc, k_pad, bits, d_sc, d_idx);
            cudaMemcpy(h_out_sc_rm + (size_t)r0 * (size_t)nb, d_sc, (size_t)rc * (size_t)nb * sizeof(uint16_t), cudaMemcpyDeviceToHost);
            cudaMemcpy(h_out_idx_rm + (size_t)r0 * (size_t)k_pad, d_idx, (size_t)rc * (size_t)k_pad * sizeof(uint8_t), cudaMemcpyDeviceToHost);
        }
        if (cudaDeviceSynchronize() != cudaSuccess) {
            cudaGetLastError();
            ok = 0;
        }
    } else {
        cudaGetLastError();
    }
    if (d_w) cudaFree(d_w);
    if (d_pd) cudaFree(d_pd);
    if (d_sc) cudaFree(d_sc);
    if (d_idx) cudaFree(d_idx);
    pthread_mutex_unlock(&g_dev_mu[dev]);
    return ok;
}

/* ============================================================================================================
 * Fast On-GPU FP32 `FWHT128` Rotation + Argmax (`hg_cuda_try_matmul_f32`) for Bespoke C11 Engines
 *   Eliminates 240+ CPU OpenMP `rot_quant` barriers per token AND 1 MB `lm_head` PCIe copies on greedy decode!
 * ============================================================================================================ */

/* 1-Barrier Warp-Shuffle FWHT-128 + 1-Barrier Max Reduction (`22` barriers -> `2` barriers!) */
__device__ __forceinline__ float d_fwht128_1block(float v, int tid, float *s_v) {
    int lane = tid & 31;
    int warp_id = tid >> 5;
    #pragma unroll
    for (int h = 1; h < 32; h <<= 1) {
        float partner = d_shfl_xor_f32(v, h);
        v = ((lane & h) == 0) ? (v + partner) : (partner - v);
    }
    s_v[tid] = v;
    __syncthreads();
    float a0 = s_v[lane], a1 = s_v[lane + 32], a2 = s_v[lane + 64], a3 = s_v[lane + 96];
    float b0 = a0 + a1, b1 = a0 - a1, b2 = a2 + a3, b3 = a2 - a3;
    if (warp_id == 0) return b0 + b2;
    if (warp_id == 1) return b1 + b3;
    if (warp_id == 2) return b0 - b2;
    return b1 - b3;
}

__device__ __forceinline__ float d_block_max128(float v, int tid, float *s_wmax) {
    int lane = tid & 31;
    int warp_id = tid >> 5;
    #pragma unroll
    for (int m = 16; m > 0; m >>= 1) {
        v = fmaxf(v, d_shfl_xor_f32(v, m));
    }
    if (lane == 0) s_wmax[warp_id] = v;
    __syncthreads();
    return fmaxf(fmaxf(s_wmax[0], s_wmax[1]), fmaxf(s_wmax[2], s_wmax[3]));
}

__global__ void k_f32_rot_quant(
    const float * __restrict__ d_x,
    const float * __restrict__ d_pre_diag,
    int T, int K_orig, int K_pad,
    int8_t * __restrict__ X_q, float * __restrict__ X_sc
) {
    int b = blockIdx.x, t = blockIdx.y, tid = threadIdx.x;
    int nb = K_pad >> 7;
    if (b >= nb || t >= T) return;

    __shared__ float s_v[128];
    __shared__ float s_wmax[4];

    int col = b * 128 + tid;
    float xv = (col < K_orig) ? __ldg(&d_x[(size_t)t * (size_t)K_orig + (size_t)col]) : 0.0f;
    float rv = d_fwht128_1block(xv * __ldg(&d_pre_diag[col]), tid, s_v) * 0.08838834764831845f;
    float mx = d_block_max128(fabsf(rv), tid, s_wmax);
    if (mx < 1e-20f || !isfinite(mx)) {
        if (tid == 0) X_sc[(size_t)t * nb + b] = 0.0f;
        X_q[(size_t)t * K_pad + col] = 0;
    } else {
        if (tid == 0) X_sc[(size_t)t * nb + b] = mx * (1.0f / 127.0f);
        X_q[(size_t)t * K_pad + col] = (int8_t)rintf(fminf(127.0f, fmaxf(-127.0f, rv * (127.0f / mx))));
    }
}

__global__ void k_argmax_f32(const float * __restrict__ d_v, int n, int * __restrict__ out_idx) {
    __shared__ float s_val[256];
    __shared__ int   s_idx[256];
    int tid = threadIdx.x;
    float bv = -1e38f;
    int   bi = 0;
    for (int i = tid; i < n; i += 256) {
        float v = d_v[i];
        if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
    }
    s_val[tid] = bv;
    s_idx[tid] = bi;
    __syncthreads();
    for (int st = 128; st > 0; st >>= 1) {
        if (tid < st) {
            float v2 = s_val[tid + st];
            int   i2 = s_idx[tid + st];
            if (v2 > s_val[tid] || (v2 == s_val[tid] && i2 < s_idx[tid])) {
                s_val[tid] = v2;
                s_idx[tid] = i2;
            }
        }
        __syncthreads();
    }
    if (tid == 0) *out_idx = s_idx[0];
}

extern "C" int hg_cuda_try_matmul_f32(
    const uint8_t *h_tiles, const uint16_t *h_scales, const float *h_pre_diag,
    uint32_t R, uint32_t K, uint32_t bits,
    const float *h_X, float *h_Y, int T, int act_mode, int *out_argmax
) {
    if (!h_tiles || !h_scales || !h_pre_diag || !h_X || (!h_Y && !out_argmax)) return 0;
    size_t nb = K / 128u;
    size_t bstride = (bits == 8u) ? 2048u : ((bits == 2u) ? 512u : 1024u);
    size_t tiles_b = (size_t)(R / 16u) * nb * bstride;
    size_t scales_b = (size_t)R * nb * 2u;
    size_t pd_b = (size_t)K * sizeof(float);
    if (T <= 0 || (R & 15u) != 0 || (K & 127u) != 0) return 0;
    if (tiles_b < (size_t)128 * 1024 && T < 4) return 0;

    pthread_mutex_lock(&g_mu);
    ensure_init_locked();
    if (!g_enabled) { pthread_mutex_unlock(&g_mu); return 0; }

    uint32_t idx = ptr_hash(h_tiles);
    cache_slot_t *slot = NULL;
    for (uint32_t probe = 0; probe < 1024u; probe++) {
        cache_slot_t *s = &g_ht[(idx + probe) & (HT_CAP - 1u)];
        if (s->status == 0) { slot = s; break; }
        if (s->h_tiles == h_tiles) { slot = s; break; }
    }
    if (!slot || slot->status == -1) { pthread_mutex_unlock(&g_mu); return 0; }

    if (slot->status == 0) {
        int dev_pick = pick_best_fit_gpu_locked(tiles_b + scales_b + pd_b, (size_t)1280 * 1024 * 1024);
        int placed = 0;
        if (dev_pick >= 0) {
            cudaSetDevice(dev_pick);
            uint8_t *dt = NULL; uint16_t *ds = NULL; float *dpd = NULL;
            if (cudaMalloc(&dt, tiles_b) == cudaSuccess &&
                cudaMalloc(&ds, scales_b) == cudaSuccess &&
                cudaMalloc(&dpd, pd_b) == cudaSuccess) {
                cudaMemcpy(dt, h_tiles, tiles_b, cudaMemcpyHostToDevice);
                cudaMemcpy(ds, h_scales, scales_b, cudaMemcpyHostToDevice);
                cudaMemcpy(dpd, h_pre_diag, pd_b, cudaMemcpyHostToDevice);
                if (R < 65536u && tiles_b >= (size_t)16 * 1024 * 1024) {
                    release_host_pages(h_tiles, tiles_b);
                    release_host_pages(h_scales, scales_b);
                }
                slot->h_tiles = h_tiles;
                slot->d_tiles = dt;
                slot->d_scales = ds;
                slot->d_pre_diag = dpd;
                slot->dev = dev_pick;
                slot->status = 1;
                placed = 1;
            } else {
                if (dt) cudaFree(dt);
                if (ds) cudaFree(ds);
                if (dpd) cudaFree(dpd);
                cudaGetLastError();
            }
        }
        if (!placed) {
            slot->h_tiles = h_tiles;
            slot->status = -1;
            pthread_mutex_unlock(&g_mu);
            return 0;
        }
    } else if (slot->d_pre_diag == NULL) {
        cudaSetDevice(slot->dev);
        float *dpd = NULL;
        if (cudaMalloc(&dpd, pd_b) == cudaSuccess) {
            cudaMemcpy(dpd, h_pre_diag, pd_b, cudaMemcpyHostToDevice);
            slot->d_pre_diag = dpd;
        } else {
            cudaGetLastError();
            pthread_mutex_unlock(&g_mu);
            return 0;
        }
    }

    int dev = slot->dev;
    const uint8_t  *d_tiles_ptr  = slot->d_tiles;
    const uint16_t *d_scales_ptr = slot->d_scales;
    const float    *d_pd_ptr     = slot->d_pre_diag;
    pthread_mutex_unlock(&g_mu);

    pthread_mutex_lock(&g_dev_mu[dev]);
    cudaSetDevice(dev);
    cudaStream_t st = g_st[dev];
    size_t x_b   = (size_t)T * (size_t)K * sizeof(float);
    size_t xq_b  = (size_t)T * (size_t)K;
    size_t xsc_b = (size_t)T * nb * sizeof(float);
    int out_R = (act_mode == 1 || act_mode == 2) ? (int)(R / 2u) : (int)R;
    size_t y_b   = (size_t)T * (size_t)out_R * sizeof(float);

    #define ENSURE_F32_BUF(ptr, cap, need, T_elem) do { \
        if ((need) > (cap)) { \
            size_t new_b = (need) * 2u; \
            T_elem *np_ = NULL; \
            if (cudaMalloc(&np_, new_b) != cudaSuccess) { \
                cudaGetLastError(); \
                pthread_mutex_unlock(&g_dev_mu[dev]); \
                return 0; \
            } \
            if (ptr) cudaFree(ptr); \
            (ptr) = np_; \
            (cap) = new_b; \
        } \
    } while (0)
    ENSURE_F32_BUF(g_dxf32[dev], g_dxf32_cap[dev], x_b,   float);
    ENSURE_F32_BUF(g_dxq[dev],   g_dxq_cap[dev],   xq_b,  int8_t);
    ENSURE_F32_BUF(g_dxsc[dev],  g_dxsc_cap[dev],  xsc_b, float);
    ENSURE_F32_BUF(g_dy[dev],    g_dy_cap[dev],    y_b,   float);
    if (out_argmax && !g_dargmax[dev]) {
        if (cudaMalloc(&g_dargmax[dev], sizeof(int)) != cudaSuccess) {
            cudaGetLastError();
            pthread_mutex_unlock(&g_dev_mu[dev]);
            return 0;
        }
    }
    #undef ENSURE_F32_BUF

    size_t need_out_pin = (h_Y ? y_b : 0u) + (out_argmax ? 16u : 0u);
    if (x_b <= (8u << 20) && need_out_pin <= (8u << 20) && ensure_pinned_bufs_locked(dev, x_b, need_out_pin < 64u ? 64u : need_out_pin)) {
        memcpy(g_pin_in[dev], h_X, x_b);
        cudaMemcpyAsync(g_dxf32[dev], g_pin_in[dev], x_b, cudaMemcpyHostToDevice, st);
        k_f32_rot_quant<<<dim3((unsigned int)nb, (unsigned int)T), 128, 0, st>>>(
            g_dxf32[dev], d_pd_ptr, T, (int)K, (int)K, g_dxq[dev], g_dxsc[dev]
        );
        if (act_mode == 0 && (bits == 4u || bits == 2u) && T >= 12) {
            launch_dev_hg_16r(
                d_tiles_ptr, d_scales_ptr, NULL, (int)R, (int)R, (int)K, (int)bits, 0,
                g_dxq[dev], g_dxsc[dev], g_dy[dev], T, st
            );
        } else {
            k_hg_accel_16r<<<dim3(R >> 4, (T + 3) / 4), 256, 0, st>>>(
                d_tiles_ptr, d_scales_ptr, (int)R, (int)K, (int)bits,
                g_dxq[dev], g_dxsc[dev], g_dy[dev], T, act_mode
            );
        }
        if (out_argmax && T == 1) {
            k_argmax_f32<<<1, 256, 0, st>>>(g_dy[dev], out_R, g_dargmax[dev]);
            cudaMemcpyAsync(g_pin_out[dev], g_dargmax[dev], sizeof(int), cudaMemcpyDeviceToHost, st);
            if (h_Y) {
                cudaMemcpyAsync(g_pin_out[dev] + 16, g_dy[dev], y_b, cudaMemcpyDeviceToHost, st);
            }
            cudaStreamSynchronize(st);
            memcpy(out_argmax, g_pin_out[dev], sizeof(int));
            if (h_Y) memcpy(h_Y, g_pin_out[dev] + 16, y_b);
        } else {
            cudaMemcpyAsync(g_pin_out[dev], g_dy[dev], y_b, cudaMemcpyDeviceToHost, st);
            cudaStreamSynchronize(st);
            memcpy(h_Y, g_pin_out[dev], y_b);
        }
    } else {
        cudaMemcpyAsync(g_dxf32[dev], h_X, x_b, cudaMemcpyHostToDevice, st);
        k_f32_rot_quant<<<dim3((unsigned int)nb, (unsigned int)T), 128, 0, st>>>(
            g_dxf32[dev], d_pd_ptr, T, (int)K, (int)K, g_dxq[dev], g_dxsc[dev]
        );
        if (act_mode == 0 && (bits == 4u || bits == 2u) && T >= 12) {
            launch_dev_hg_16r(
                d_tiles_ptr, d_scales_ptr, NULL, (int)R, (int)R, (int)K, (int)bits, 0,
                g_dxq[dev], g_dxsc[dev], g_dy[dev], T, st
            );
        } else {
            k_hg_accel_16r<<<dim3(R >> 4, (T + 3) / 4), 256, 0, st>>>(
                d_tiles_ptr, d_scales_ptr, (int)R, (int)K, (int)bits,
                g_dxq[dev], g_dxsc[dev], g_dy[dev], T, act_mode
            );
        }
        if (h_Y) cudaMemcpyAsync(h_Y, g_dy[dev], y_b, cudaMemcpyDeviceToHost, st);
        if (out_argmax && T == 1) {
            k_argmax_f32<<<1, 256, 0, st>>>(g_dy[dev], out_R, g_dargmax[dev]);
            cudaMemcpyAsync(out_argmax, g_dargmax[dev], sizeof(int), cudaMemcpyDeviceToHost, st);
        }
        cudaStreamSynchronize(st);
    }
    pthread_mutex_unlock(&g_dev_mu[dev]);
    return 1;
}

/* ============================================================================================================
 * 100% Zero-Copy GPU-Resident Universal Transformer / MoE Forward Engine (`hg_cuda_uhg_*`)
 *   Keeps ALL activations, RMSNorm, QK-Norm, RoPE, BF16 KV-Cache, Online-Softmax GQA Attention,
 *   SwiGLU/GeGLU/MoE FFN, and LM-Head Argmax inside GPU VRAM across all layers (0 PCIe ping-pong)!
 * ============================================================================================================ */

#include "../models/hg_cuda_hook.h"

typedef struct {
    int       present;
    uint32_t  r_orig, k_orig, r_pad, k_pad, bits;
    float    *d_pre_diag;
    uint16_t *d_scales;
    uint8_t  *d_tiles;
} dev_uhg_mat_t;

typedef struct {
    dev_uhg_mat_t gate, up, down, gate_up;
} dev_uhg_exp_t;

typedef struct {
    float         *d_in_norm, *d_post_attn_norm, *d_pre_ffn_norm, *d_post_ffn_norm;
    float         *d_q_bias, *d_k_bias, *d_v_bias, *d_o_bias;
    float         *d_q_norm, *d_k_norm;
    int            q_norm_per_head;
    dev_uhg_mat_t  q_proj, k_proj, v_proj, qkv_proj, o_proj;
    dev_uhg_mat_t  gate_proj, up_proj, gate_up_proj, down_proj;
    float         *d_router_w, *d_router_bias, *d_shared_gate_w;
    dev_uhg_exp_t *experts;
    dev_uhg_exp_t *d_experts; /* Device-resident expert descriptor table (0 CPU sync MoE!) */
    dev_uhg_exp_t  shared_exp;
    uint16_t      *d_k_cache, *d_v_cache;
} dev_uhg_layer_t;

#ifndef __HIP_PLATFORM_AMD__
typedef struct {
    int             warmup_done;
    int             ready;
    int             T;
    int             slot_stride;
    cudaGraph_t     graph;
    cudaGraphExec_t exec;
} uhg_graph_slot_t;
#endif

typedef struct uhg_gpu_ctx_s {
    int              active;
    int              dev;
    int              max_seq;
    int              use_cuda_graphs;
    uint32_t         n_layers, d_model, ffn_dim, vocab_size;
    uint32_t         n_heads, n_kv_heads, head_dim, rot_dim;
    uint32_t         rope_style, act_kind, norm_add_one, tie_word_embeddings;
    uint32_t         n_experts, moe_top_k, moe_ffn_dim, norm_topk_prob;
    uint32_t         has_shared_expert, shared_ffn_dim, has_gemma2_4norms;
    float            rms_eps, embed_scale, routed_scaling_factor;
    float            attn_softcap, final_softcap, attn_scale;
    float           *d_inv_freq, *d_final_norm, *d_lm_head_bias;
    dev_uhg_mat_t    embed_tokens, lm_head;
    dev_uhg_layer_t *layers;

    /* Persistent VRAM activation workspace + Slot-Isolated Clubbing & CUDA Graph staging */
    size_t   tok_cap, out_cap, max_k_pad, max_r_pad, max_ffn;
    int     *d_step_meta;   /* [4 * tok_cap]: packed [ids | slots | pos | out_rows] */
    int     *h_step_pin;    /* Page-locked host mirror of `d_step_meta` */
    int     *d_argmax;      /* [out_cap] */
    int     *h_argmax_pin;  /* Page-locked host mirror of `d_argmax` */
    int     *d_moe_ids;
    float   *d_x, *d_xn, *d_q, *d_k, *d_v, *d_qkv, *d_att_o, *d_proj_o;
    float   *d_gate, *d_up, *d_gu, *d_eout, *d_sho, *d_moe_w, *d_logits;
    int8_t  *d_xq;
    float   *d_xsc;
#ifndef __HIP_PLATFORM_AMD__
    uhg_graph_slot_t graphs[8];
#endif
} uhg_gpu_ctx_t;

__global__ void k_uhg_embed(
    const int * __restrict__ d_ids, int T,
    const uint8_t * __restrict__ d_tiles, const uint16_t * __restrict__ d_scales, const float * __restrict__ d_pre_diag,
    uint32_t r_orig, uint32_t k_pad, uint32_t bits, uint32_t D, float esc,
    float * __restrict__ out_x
) {
    int b = blockIdx.x, t = blockIdx.y, tid = threadIdx.x; /* tid = 0..127 */
    int nb = (int)(k_pad >> 7);
    if (b >= nb || t >= T) return;

    uint32_t id = (uint32_t)d_ids[t];
    if (id >= r_orig) id = 0;
    uint32_t rg = id >> 4;
    uint32_t r  = id & 15u;
    size_t bstride = (bits == 2u) ? 512u : 1024u;
    const uint8_t *wb = d_tiles + ((size_t)rg * (size_t)nb + (size_t)b) * bstride;
    float sc = d_fp16_f32(d_scales[((size_t)rg * (size_t)nb + (size_t)b) * 16u + r]);

    const float lut16_f[16] = {-127.f,-96.f,-75.f,-58.f,-44.f,-31.f,-18.f,-6.f,6.f,18.f,31.f,44.f,58.f,75.f,96.f,127.f};
    const float lut4_f[4]   = {-127.f,-38.f,38.f,127.f};

    __shared__ float s_v[128];
    float val = 0.0f;
    if (bits == 4u) {
        int s = tid >> 3;
        int rem = tid & 7;
        int j = rem & 3;
        uint8_t pk = wb[s * 64 + r * 4 + j];
        uint8_t idx = (rem < 4) ? (pk & 0x0Fu) : (pk >> 4);
        val = lut16_f[idx] * sc;
    } else {
        int s = tid >> 4;
        int rem = tid & 15;
        int j = rem & 3;
        int sh = (rem >> 2) * 2;
        uint8_t pk = wb[s * 64 + r * 4 + j];
        val = lut4_f[(pk >> sh) & 3u] * sc;
    }
    float rot_val = d_fwht128_1block(val, tid, s_v);
    uint32_t col = (uint32_t)b * 128u + (uint32_t)tid;
    if (col < D) {
        out_x[(size_t)t * D + col] = (rot_val * 0.08838834764831845f * d_pre_diag[col]) * esc;
    }
}

__device__ __forceinline__ float d_block_sum256(float v, int tid, float *s_wsum) {
    int lane = tid & 31;
    int warp_id = tid >> 5;
    #pragma unroll
    for (int m = 16; m > 0; m >>= 1) {
        v += d_shfl_xor_f32(v, m);
    }
    if (lane == 0) s_wsum[warp_id] = v;
    __syncthreads();
    return (s_wsum[0] + s_wsum[1] + s_wsum[2] + s_wsum[3]) +
           (s_wsum[4] + s_wsum[5] + s_wsum[6] + s_wsum[7]);
}

__global__ void k_uhg_rmsnorm(
    const float * __restrict__ x, const float * __restrict__ w, float * __restrict__ out,
    int D, float eps, int add_one
) {
    int t = blockIdx.x, tid = threadIdx.x;
    const float *xt = x + (size_t)t * D;
    float *ot = out + (size_t)t * D;
    __shared__ float s_wsum[8];
    float ss = 0.0f;
    for (int i = tid; i < D; i += 256) {
        float v = xt[i];
        ss += v * v;
    }
    float tot_ss = d_block_sum256(ss, tid, s_wsum);
    float inv = rsqrtf(tot_ss * (1.0f / (float)D) + eps);
    if (add_one) {
        for (int i = tid; i < D; i += 256) ot[i] = (xt[i] * inv) * (1.0f + w[i]);
    } else {
        for (int i = tid; i < D; i += 256) ot[i] = (xt[i] * inv) * w[i];
    }
}

__global__ void k_uhg_split_qkv(
    const float * __restrict__ qkv, float * __restrict__ q, float * __restrict__ k, float * __restrict__ v,
    int T, int q_dim, int kv_dim
) {
    int tot = q_dim + 2 * kv_dim;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * tot) return;
    int t = idx / tot, c = idx % tot;
    float val = qkv[idx];
    if (c < q_dim) q[(size_t)t * q_dim + c] = val;
    else if (c < q_dim + kv_dim) k[(size_t)t * kv_dim + (c - q_dim)] = val;
    else v[(size_t)t * kv_dim + (c - q_dim - kv_dim)] = val;
}

__device__ __forceinline__ uint16_t d_f32_to_bf16_rne(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7FFFFFFFu) < 0x7F800000u) u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

__device__ __forceinline__ float d_bf16_to_f32_u16(uint16_t b) {
    return __uint_as_float(((uint32_t)b) << 16);
}

__global__ void k_uhg_qknorm_rope_kv_slotted(
    float * __restrict__ q_buf, float * __restrict__ k_buf, const float * __restrict__ v_buf,
    const float * __restrict__ q_norm, const float * __restrict__ k_norm, int per_head_norm,
    const float * __restrict__ inv_freq,
    uint16_t * __restrict__ k_cache, uint16_t * __restrict__ v_cache,
    const int * __restrict__ d_slots, const int * __restrict__ d_pos, int slot_stride,
    int Hq, int Hkv, int hd, int rot_dim, int rope_style, float eps, int add_one
) {
    int h_all = blockIdx.x, t = blockIdx.y, tid = threadIdx.x; /* block = 128 */
    int is_k = (h_all >= Hq);
    int h = is_k ? (h_all - Hq) : h_all;
    float *vh = is_k ? (k_buf + ((size_t)t * Hkv + h) * hd) : (q_buf + ((size_t)t * Hq + h) * hd);
    const float *nw = is_k ? k_norm : q_norm;

    if (nw && per_head_norm) {
        __shared__ float s_wsum[4];
        float ss = 0.0f;
        for (int i = tid; i < hd; i += 128) { float v = vh[i]; ss += v * v; }
        int lane = tid & 31, wid = tid >> 5;
        #pragma unroll
        for (int m = 16; m > 0; m >>= 1) ss += d_shfl_xor_f32(ss, m);
        if (lane == 0) s_wsum[wid] = ss;
        __syncthreads();
        float inv = rsqrtf((s_wsum[0] + s_wsum[1] + s_wsum[2] + s_wsum[3]) * (1.0f / (float)hd) + eps);
        for (int i = tid; i < hd; i += 128) {
            vh[i] = (vh[i] * inv) * (add_one ? (1.0f + nw[i]) : nw[i]);
        }
        __syncthreads();
    }

    int half = rot_dim >> 1;
    int pos_i = d_pos[t];
    float pos = (float)pos_i;
    for (int i = tid; i < half; i += 128) {
        float ang = pos * inv_freq[i];
        float cs = cosf(ang), sn = sinf(ang);
        if (rope_style == 0) {
            float x0 = vh[i], x1 = vh[i + half];
            vh[i]        = x0 * cs - x1 * sn;
            vh[i + half] = x1 * cs + x0 * sn;
        } else {
            float x0 = vh[2 * i], x1 = vh[2 * i + 1];
            vh[2 * i]     = x0 * cs - x1 * sn;
            vh[2 * i + 1] = x1 * cs + x0 * sn;
        }
    }
    __syncthreads();

    if (is_k) {
        int slot_i = d_slots[t];
        int kv_dim = Hkv * hd;
        size_t kv_row = (size_t)slot_i * (size_t)slot_stride + (size_t)pos_i;
        uint16_t *kc = k_cache + kv_row * (size_t)kv_dim + h * hd;
        uint16_t *vc = v_cache + kv_row * (size_t)kv_dim + h * hd;
        const float *vsrc = v_buf + ((size_t)t * Hkv + h) * hd;
        for (int i = tid; i < hd; i += 128) {
            kc[i] = d_f32_to_bf16_rne(vh[i]);
            vc[i] = d_f32_to_bf16_rne(vsrc[i]);
        }
    }
}

/*
 * Slot-Isolated Online-Softmax FlashDecoding Causal GQA Attention:
 *   Each token `t` reads `slot = d_slots[t]` and `seq_len = d_pos[t] + 1` from device memory
 *   (enabling 1-launch CUDA Graph capture!) and attends STRICTLY within `[slot * slot_stride .. + seq_len)`.
 *   Cross-user KV leakage is mathematically impossible (`slot_a` never touches `slot_b`).
 */
__global__ void k_uhg_gqa_attn_slotted(
    const float * __restrict__ q_buf,
    const uint16_t * __restrict__ k_cache,
    const uint16_t * __restrict__ v_cache,
    float * __restrict__ att_o,
    const int * __restrict__ d_slots, const int * __restrict__ d_pos, int slot_stride,
    int Hq, int Hkv, int hd, float sc, float acap
) {
    int h = blockIdx.x, t = blockIdx.y;
    int warp_id = threadIdx.x >> 5; /* 0..3 */
    int lane    = threadIdx.x & 31;
    int slot_i  = d_slots[t];
    int seq_len = d_pos[t] + 1;
    int kv_mul  = Hq / Hkv;
    int kvh     = h / kv_mul;
    int kv_dim  = Hkv * hd;
    size_t slot_base = (size_t)slot_i * (size_t)slot_stride * (size_t)kv_dim;
    const uint16_t *slot_k = k_cache + slot_base;
    const uint16_t *slot_v = v_cache + slot_base;

    const float *qh = q_buf + ((size_t)t * Hq + h) * hd;
    float q_reg[8] = {0.f};
    float o_reg[8] = {0.f};
    for (int c = 0; c * 32 + lane < hd && c < 8; c++) {
        q_reg[c] = qh[c * 32 + lane];
    }

    float m_i = -1e30f;
    float l_i = 0.0f;

    for (int pos = warp_id; pos < seq_len; pos += 4) {
        const uint16_t *kh = slot_k + (size_t)pos * kv_dim + kvh * hd;
        float dot = 0.0f;
        for (int c = 0; c * 32 + lane < hd && c < 8; c++) {
            dot += q_reg[c] * d_bf16_to_f32_u16(__ldg(&kh[c * 32 + lane]));
        }
        #ifdef __HIP_PLATFORM_AMD__
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_down(dot, off, 32);
        dot = __shfl(dot, 0, 32);
        #else
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_down_sync(0xffffffffu, dot, off);
        dot = __shfl_sync(0xffffffffu, dot, 0);
        #endif

        float s = dot * sc;
        if (acap > 0.0f) s = acap * tanhf(s / acap);

        float m_new = fmaxf(m_i, s);
        float alpha = expf(m_i - m_new);
        float beta  = expf(s - m_new);
        l_i = l_i * alpha + beta;
        const uint16_t *vh = slot_v + (size_t)pos * kv_dim + kvh * hd;
        for (int c = 0; c * 32 + lane < hd && c < 8; c++) {
            o_reg[c] = o_reg[c] * alpha + beta * d_bf16_to_f32_u16(__ldg(&vh[c * 32 + lane]));
        }
        m_i = m_new;
    }

    __shared__ float sm_m[4];
    __shared__ float sm_l[4];
    __shared__ float sm_o[4][256];
    if (lane == 0) { sm_m[warp_id] = m_i; sm_l[warp_id] = l_i; }
    for (int c = 0; c * 32 + lane < hd && c < 8; c++) {
        sm_o[warp_id][c * 32 + lane] = o_reg[c];
    }
    __syncthreads();

    if (warp_id == 0) {
        float m_max = -1e30f;
        for (int w = 0; w < 4; w++) if (sm_m[w] > m_max) m_max = sm_m[w];
        float l_sum = 0.0f;
        float w_scale[4];
        for (int w = 0; w < 4; w++) {
            w_scale[w] = (sm_l[w] > 0.0f) ? expf(sm_m[w] - m_max) : 0.0f;
            l_sum += sm_l[w] * w_scale[w];
        }
        float inv_l = 1.0f / (l_sum + 1e-20f);
        float *oh = att_o + ((size_t)t * Hq + h) * hd;
        for (int c = 0; c * 32 + lane < hd && c < 8; c++) {
            int d = c * 32 + lane;
            float acc = sm_o[0][d] * w_scale[0] + sm_o[1][d] * w_scale[1] +
                        sm_o[2][d] * w_scale[2] + sm_o[3][d] * w_scale[3];
            oh[d] = acc * inv_l;
        }
    }
}

__global__ void k_uhg_gather_rmsnorm(
    const float * __restrict__ x, const int * __restrict__ d_out_rows,
    const float * __restrict__ w, float * __restrict__ out,
    int D, float eps, int add_one
) {
    int u = blockIdx.x, tid = threadIdx.x;
    int row = d_out_rows[u];
    const float *xt = x + (size_t)row * D;
    float *ot = out + (size_t)u * D;
    __shared__ float s_wsum[8];
    float ss = 0.0f;
    for (int i = tid; i < D; i += 256) {
        float v = xt[i];
        ss += v * v;
    }
    float tot_ss = d_block_sum256(ss, tid, s_wsum);
    float inv = rsqrtf(tot_ss * (1.0f / (float)D) + eps);
    if (add_one) {
        for (int i = tid; i < D; i += 256) ot[i] = (xt[i] * inv) * (1.0f + w[i]);
    } else {
        for (int i = tid; i < D; i += 256) ot[i] = (xt[i] * inv) * w[i];
    }
}

__global__ void k_argmax_f32_batched(const float * __restrict__ logits, int V, int * __restrict__ out_idx) {
    int u = blockIdx.x;
    int tid = threadIdx.x;
    const float *lg = logits + (size_t)u * (size_t)V;
    __shared__ float s_val[256];
    __shared__ int   s_idx[256];
    float bv = -1e38f;
    int   bi = 0;
    for (int i = tid; i < V; i += 256) {
        float v = lg[i];
        if (v > bv) { bv = v; bi = i; }
    }
    s_val[tid] = bv;
    s_idx[tid] = bi;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            float ov = s_val[tid + s];
            int   oi = s_idx[tid + s];
            if (ov > s_val[tid] || (ov == s_val[tid] && oi < s_idx[tid])) {
                s_val[tid] = ov;
                s_idx[tid] = oi;
            }
        }
        __syncthreads();
    }
    if (tid == 0) out_idx[u] = s_idx[0];
}

__global__ void k_uhg_add_scaled(float * __restrict__ dst, const float * __restrict__ src, float scale, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += scale * src[i];
}

__global__ void k_uhg_glu(float * __restrict__ gate, const float * __restrict__ up, int n, uint32_t act_kind) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float x = gate[i];
    float a = (act_kind == 1u)
        ? (0.5f * x * (1.0f + tanhf(0.7978845608028654f * (x + 0.044715f * x * x * x))))
        : (x / (1.0f + expf(-x)));
    gate[i] = a * up[i];
}

__global__ void k_uhg_fused_glu(const float * __restrict__ gu, float * __restrict__ out, int T, int ffn_d, uint32_t act_kind) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * ffn_d) return;
    int t = idx / ffn_d, c = idx % ffn_d;
    float x = gu[(size_t)t * ffn_d * 2 + c];
    float u = gu[(size_t)t * ffn_d * 2 + ffn_d + c];
    float a = (act_kind == 1u)
        ? (0.5f * x * (1.0f + tanhf(0.7978845608028654f * (x + 0.044715f * x * x * x))))
        : (x / (1.0f + expf(-x)));
    out[idx] = a * u;
}

__global__ void k_uhg_softcap(float * __restrict__ v, int n, float cap) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) v[i] = cap * tanhf(v[i] / cap);
}

__global__ void k_uhg_moe_router(
    const float * __restrict__ d_xn, const float * __restrict__ router_w, const float * __restrict__ router_b,
    int E_cnt, int D, int top_k, int norm_topk, float r_scale,
    int * __restrict__ out_ids, float * __restrict__ out_w
) {
    int t = blockIdx.x;
    const float *xt = d_xn + (size_t)t * D;
    int *t_ids   = out_ids + (size_t)t * top_k;
    float *t_w   = out_w   + (size_t)t * top_k;

    __shared__ float s_logits[512];
    int tid = threadIdx.x;
    for (int e = tid; e < E_cnt && e < 512; e += 256) {
        const float *rw = router_w + (size_t)e * D;
        float dot = router_b ? router_b[e] : 0.0f;
        for (int i = 0; i < D; i++) dot += xt[i] * rw[i];
        s_logits[e] = dot;
    }
    __syncthreads();
    if (tid == 0) {
        int lim_e = E_cnt < 512 ? E_cnt : 512;
        float mx = -1e30f;
        for (int e = 0; e < lim_e; e++) if (s_logits[e] > mx) mx = s_logits[e];
        float sp = 0.0f;
        for (int e = 0; e < lim_e; e++) { s_logits[e] = expf(s_logits[e] - mx); sp += s_logits[e]; }
        for (int e = 0; e < lim_e; e++) s_logits[e] /= (sp + 1e-20f);
        int k_lim = top_k <= 32 ? top_k : 32;
        float tsum = 0.0f;
        for (int k = 0; k < k_lim; k++) {
            int bi = 0; float bv = -1.0f;
            for (int e = 0; e < lim_e; e++) if (s_logits[e] > bv) { bv = s_logits[e]; bi = e; }
            t_ids[k] = bi;
            t_w[k] = bv;
            tsum += bv;
            s_logits[bi] = -2.0f;
        }
        for (int k = 0; k < k_lim; k++) {
            float w = norm_topk ? (t_w[k] / (tsum + 1e-20f)) : t_w[k];
            t_w[k] = w * r_scale;
        }
    }
}

/* 100% GPU-Resident Indirect MoE Kernels (which_mat: 0=gate, 1=up, 2=down, 3=gate_up) — ZERO CPU sync! */
__device__ __forceinline__ const dev_uhg_mat_t *d_pick_exp_mat(const dev_uhg_exp_t *ex, int which_mat) {
    if (which_mat == 0) return &ex->gate;
    if (which_mat == 1) return &ex->up;
    if (which_mat == 2) return &ex->down;
    return &ex->gate_up;
}

__global__ void k_uhg_moe_ind_rot_quant(
    const float * __restrict__ d_in, int per_pair_in,
    const dev_uhg_exp_t * __restrict__ d_experts, const int * __restrict__ d_moe_ids,
    int top_k, int which_mat, int K_orig, int K_pad,
    int8_t * __restrict__ X_q, float * __restrict__ X_sc
) {
    int b = blockIdx.x, pair = blockIdx.y, tid = threadIdx.x;
    int nb = K_pad >> 7;
    if (b >= nb) return;
    int t = pair / top_k;
    int eid = d_moe_ids[pair];
    const dev_uhg_mat_t *M = d_pick_exp_mat(&d_experts[eid], which_mat);
    const float *src = d_in + (size_t)(per_pair_in ? pair : t) * (size_t)K_orig;

    __shared__ float s_v[128];
    __shared__ float s_wmax[4];
    int col = b * 128 + tid;
    float xv = (col < K_orig) ? __ldg(&src[col]) : 0.0f;
    float rv = d_fwht128_1block(xv * __ldg(&M->d_pre_diag[col]), tid, s_v) * 0.08838834764831845f;
    float mx = d_block_max128(fabsf(rv), tid, s_wmax);
    if (mx < 1e-20f || !isfinite(mx)) {
        if (tid == 0) X_sc[(size_t)pair * nb + b] = 0.0f;
        X_q[(size_t)pair * K_pad + col] = 0;
    } else {
        if (tid == 0) X_sc[(size_t)pair * nb + b] = mx * (1.0f / 127.0f);
        X_q[(size_t)pair * K_pad + col] = (int8_t)rintf(fminf(127.0f, fmaxf(-127.0f, rv * (127.0f / mx))));
    }
}

__global__ void k_uhg_moe_ind_linear(
    const dev_uhg_exp_t * __restrict__ d_experts, const int * __restrict__ d_moe_ids, const float * __restrict__ d_moe_w,
    int top_k, int which_mat, int accum_to_tok,
    const int8_t * __restrict__ X_q, const float * __restrict__ X_sc,
    float * __restrict__ d_out
) {
    int rg = blockIdx.x, pair = blockIdx.y;
    int eid = d_moe_ids[pair];
    const dev_uhg_mat_t *M = d_pick_exp_mat(&d_experts[eid], which_mat);
    int R_orig = (int)M->r_orig, R_pad = (int)M->r_pad, K_pad = (int)M->k_pad, bits = (int)M->bits;
    if (rg >= (R_pad >> 4)) return;

    int warp_id = threadIdx.x >> 5; /* 0..3 */
    int lane = threadIdx.x & 31;
    int r = lane & 15;
    int sub = lane >> 4;
    int nb = K_pad >> 7;
    size_t bstride = (bits == 2) ? 512u : 1024u;
    const uint8_t  *wt  = M->d_tiles + (size_t)rg * (size_t)nb * bstride;
    const uint16_t *wsc = M->d_scales + (size_t)rg * (size_t)nb * 16u;
    int my_lut_u8 = (int)(uint8_t)c_lut16_acc[r];
    const int lut4_pk = 0x7F26DA81;
    const int *xp_base = reinterpret_cast<const int *>(X_q + (size_t)pair * K_pad);

    float vs = 0.0f;
    for (int b = warp_id; b < nb; b += 4) {
        const uint32_t *wb32 = reinterpret_cast<const uint32_t *>(wt + (size_t)b * bstride);
        float ws = d_fp16_f32(__ldg(&wsc[b * 16 + r]));
        int acc = 0;
        if (bits == 4) {
            #pragma unroll
            for (int it = 0; it < 8; it++) {
                uint32_t pk = __ldg(&wb32[it * 32 + lane]);
                int s = (it << 1) + sub;
                acc = d_dp4a(d_lut16_lo(pk, my_lut_u8), __ldg(&xp_base[b * 32 + 2 * s + 0]), acc);
                acc = d_dp4a(d_lut16_hi(pk, my_lut_u8), __ldg(&xp_base[b * 32 + 2 * s + 1]), acc);
            }
        } else {
            #pragma unroll
            for (int it = 0; it < 4; it++) {
                uint32_t pk = __ldg(&wb32[it * 32 + lane]);
                int s = (it << 1) + sub;
                acc = d_dp4a(d_lut4_crumb(pk, 0, lut4_pk), __ldg(&xp_base[b * 32 + 4 * s + 0]), acc);
                acc = d_dp4a(d_lut4_crumb(pk, 2, lut4_pk), __ldg(&xp_base[b * 32 + 4 * s + 1]), acc);
                acc = d_dp4a(d_lut4_crumb(pk, 4, lut4_pk), __ldg(&xp_base[b * 32 + 4 * s + 2]), acc);
                acc = d_dp4a(d_lut4_crumb(pk, 6, lut4_pk), __ldg(&xp_base[b * 32 + 4 * s + 3]), acc);
            }
        }
        int sum32 = acc + d_shfl_xor_16(acc);
        if (sub == 0) vs += (float)sum32 * (ws * X_sc[(size_t)pair * nb + b]);
    }
    __shared__ float sm[4][16];
    if (sub == 0) sm[warp_id][r] = vs;
    __syncthreads();
    if (warp_id == 0 && sub == 0) {
        int out_r = rg * 16 + r;
        if (out_r < R_orig) {
            float tot = (sm[0][r] + sm[1][r]) + (sm[2][r] + sm[3][r]);
            (void)accum_to_tok; (void)top_k;
            d_out[(size_t)pair * R_orig + out_r] = accum_to_tok ? (tot * d_moe_w[pair]) : tot;
        }
    }
}

/* Deterministic fixed-order MoE reduction across `ki = 0 .. top_k - 1` (eliminates FP32 `atomicAdd` jitter!) */
__global__ void k_uhg_moe_reduce_det(
    const float * __restrict__ d_pair_out, float * __restrict__ d_proj_o, int T, int top_k, int D
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * D) return;
    int t = idx / D, c = idx % D;
    float acc = 0.0f;
    for (int ki = 0; ki < top_k; ki++) {
        acc += d_pair_out[((size_t)t * top_k + ki) * D + c];
    }
    d_proj_o[idx] = acc;
}

__global__ void k_uhg_shared_gate_add(
    float * __restrict__ proj_o, const float * __restrict__ sho,
    const float * __restrict__ xn, const float * __restrict__ sg_w, int T, int D
) {
    int t = blockIdx.x, tid = threadIdx.x;
    const float *xt = xn + (size_t)t * D;
    __shared__ float s_dot[256];
    float acc = 0.0f;
    for (int i = tid; i < D; i += 256) acc += xt[i] * sg_w[i];
    s_dot[tid] = acc;
    __syncthreads();
    for (int st = 128; st > 0; st >>= 1) { if (tid < st) s_dot[tid] += s_dot[tid + st]; __syncthreads(); }
    float sg = 1.0f / (1.0f + expf(-s_dot[0]));
    for (int i = tid; i < D; i += 256) {
        proj_o[(size_t)t * D + i] += sg * sho[(size_t)t * D + i];
    }
}

static void free_dev_mat(dev_uhg_mat_t *m) {
    if (!m->present) return;
    if (m->d_pre_diag) cudaFree(m->d_pre_diag);
    if (m->d_scales)   cudaFree(m->d_scales);
    if (m->d_tiles)    cudaFree(m->d_tiles);
    memset(m, 0, sizeof(*m));
}

static int upload_dev_mat(uhg_gpu_ctx_t *C, const uhg_gpu_mat_t *src, dev_uhg_mat_t *dst) {
    memset(dst, 0, sizeof(*dst));
    if (!src || !src->present) return 1;
    dst->r_orig = src->r_orig; dst->k_orig = src->k_orig;
    dst->r_pad  = src->r_pad;  dst->k_pad  = src->k_pad;
    dst->bits   = src->bits;
    size_t nb = (size_t)(src->k_pad >> 7);
    size_t bstride = (src->bits == 2u) ? 512u : 1024u;
    size_t pd_b = (size_t)src->k_pad * sizeof(float);
    size_t sc_b = (size_t)src->r_pad * nb * sizeof(uint16_t);
    size_t tl_b = (size_t)(src->r_pad >> 4) * nb * bstride;
    if (cudaMalloc(&dst->d_pre_diag, pd_b) != cudaSuccess ||
        cudaMalloc(&dst->d_scales,   sc_b) != cudaSuccess ||
        cudaMalloc(&dst->d_tiles,    tl_b) != cudaSuccess) {
        cudaGetLastError();
        free_dev_mat(dst);
        return 0;
    }
    cudaMemcpy(dst->d_pre_diag, src->pre_diag,    pd_b, cudaMemcpyHostToDevice);
    cudaMemcpy(dst->d_scales,   src->scales_fp16, sc_b, cudaMemcpyHostToDevice);
    cudaMemcpy(dst->d_tiles,    src->tiles,       tl_b, cudaMemcpyHostToDevice);
    if (tl_b >= (16u << 20)) {
        release_host_pages(src->tiles, tl_b);
        release_host_pages(src->scales_fp16, sc_b);
    }
    dst->present = 1;
    if (src->k_pad > C->max_k_pad) C->max_k_pad = src->k_pad;
    if (src->r_pad > C->max_r_pad) C->max_r_pad = src->r_pad;
    return 1;
}

static int upload_f32_1d(const float *h_ptr, size_t n_elems, float **d_out) {
    *d_out = NULL;
    if (!h_ptr || n_elems == 0) return 1;
    if (cudaMalloc(d_out, n_elems * sizeof(float)) != cudaSuccess) {
        cudaGetLastError();
        return 0;
    }
    cudaMemcpy(*d_out, h_ptr, n_elems * sizeof(float), cudaMemcpyHostToDevice);
    return 1;
}

static void uhg_dev_linear(uhg_gpu_ctx_t *C, const dev_uhg_mat_t *M, const float *d_x, const float *d_bias, float *d_y, int T, cudaStream_t st) {
    int nb = (int)(M->k_pad >> 7);
    k_f32_rot_quant<<<dim3((unsigned int)nb, (unsigned int)T), 128, 0, st>>>(
        d_x, M->d_pre_diag, T, (int)M->k_orig, (int)M->k_pad, C->d_xq, C->d_xsc
    );
    launch_dev_hg_16r(
        M->d_tiles, M->d_scales, d_bias, (int)M->r_orig, (int)M->r_pad, (int)M->k_pad, (int)M->bits, 0,
        C->d_xq, C->d_xsc, d_y, T, st
    );
}

static void uhg_dev_mlp(uhg_gpu_ctx_t *C, const dev_uhg_exp_t *ex, const float *d_in, float *d_out, int T, uint32_t ffn_d, cudaStream_t st) {
    int tot = T * (int)ffn_d;
    if (ex->gate_up.present) {
        uhg_dev_linear(C, &ex->gate_up, d_in, NULL, C->d_gu, T, st);
        k_uhg_fused_glu<<<(tot + 255) / 256, 256, 0, st>>>(C->d_gu, C->d_gate, T, (int)ffn_d, C->act_kind);
    } else {
        uhg_dev_linear(C, &ex->gate, d_in, NULL, C->d_gate, T, st);
        uhg_dev_linear(C, &ex->up,   d_in, NULL, C->d_up,   T, st);
        k_uhg_glu<<<(tot + 255) / 256, 256, 0, st>>>(C->d_gate, C->d_up, tot, C->act_kind);
    }
    uhg_dev_linear(C, &ex->down, C->d_gate, NULL, d_out, T, st);
}

static void destroy_uhg_graphs_locked(uhg_gpu_ctx_t *C) {
#ifndef __HIP_PLATFORM_AMD__
    for (int i = 0; i < 8; i++) {
        if (C->graphs[i].ready) {
            cudaGraphExecDestroy(C->graphs[i].exec);
            cudaGraphDestroy(C->graphs[i].graph);
        }
        memset(&C->graphs[i], 0, sizeof(C->graphs[i]));
    }
#else
    (void)C;
#endif
}

static void free_uhg_ctx_locked(uhg_gpu_ctx_t *C) {
    cudaSetDevice(C->dev);
    destroy_uhg_graphs_locked(C);
    if (C->layers) {
        for (uint32_t l = 0; l < C->n_layers; l++) {
            dev_uhg_layer_t *L = &C->layers[l];
            if (L->d_in_norm) cudaFree(L->d_in_norm);
            if (L->d_post_attn_norm) cudaFree(L->d_post_attn_norm);
            if (L->d_pre_ffn_norm) cudaFree(L->d_pre_ffn_norm);
            if (L->d_post_ffn_norm) cudaFree(L->d_post_ffn_norm);
            if (L->d_q_bias) cudaFree(L->d_q_bias);
            if (L->d_k_bias) cudaFree(L->d_k_bias);
            if (L->d_v_bias) cudaFree(L->d_v_bias);
            if (L->d_o_bias) cudaFree(L->d_o_bias);
            if (L->d_q_norm) cudaFree(L->d_q_norm);
            if (L->d_k_norm) cudaFree(L->d_k_norm);
            free_dev_mat(&L->q_proj); free_dev_mat(&L->k_proj); free_dev_mat(&L->v_proj);
            free_dev_mat(&L->qkv_proj); free_dev_mat(&L->o_proj);
            free_dev_mat(&L->gate_proj); free_dev_mat(&L->up_proj);
            free_dev_mat(&L->gate_up_proj); free_dev_mat(&L->down_proj);
            if (L->d_router_w) cudaFree(L->d_router_w);
            if (L->d_router_bias) cudaFree(L->d_router_bias);
            if (L->d_shared_gate_w) cudaFree(L->d_shared_gate_w);
            if (L->d_experts) cudaFree(L->d_experts);
            if (L->experts) {
                for (uint32_t e = 0; e < C->n_experts; e++) {
                    free_dev_mat(&L->experts[e].gate); free_dev_mat(&L->experts[e].up);
                    free_dev_mat(&L->experts[e].down); free_dev_mat(&L->experts[e].gate_up);
                }
                free(L->experts);
            }
            free_dev_mat(&L->shared_exp.gate); free_dev_mat(&L->shared_exp.up);
            free_dev_mat(&L->shared_exp.down); free_dev_mat(&L->shared_exp.gate_up);
            if (L->d_k_cache) cudaFree(L->d_k_cache);
            if (L->d_v_cache) cudaFree(L->d_v_cache);
        }
        free(C->layers);
    }
    free_dev_mat(&C->embed_tokens);
    if (!C->tie_word_embeddings) free_dev_mat(&C->lm_head);
    if (C->d_inv_freq) cudaFree(C->d_inv_freq);
    if (C->d_final_norm) cudaFree(C->d_final_norm);
    if (C->d_lm_head_bias) cudaFree(C->d_lm_head_bias);
    if (C->d_step_meta) cudaFree(C->d_step_meta);
    if (C->h_step_pin) cudaFreeHost(C->h_step_pin);
    if (C->d_argmax) cudaFree(C->d_argmax);
    if (C->h_argmax_pin) cudaFreeHost(C->h_argmax_pin);
    if (C->d_moe_ids) cudaFree(C->d_moe_ids);
    if (C->d_x) cudaFree(C->d_x);
    if (C->d_xn) cudaFree(C->d_xn);
    if (C->d_q) cudaFree(C->d_q);
    if (C->d_k) cudaFree(C->d_k);
    if (C->d_v) cudaFree(C->d_v);
    if (C->d_qkv) cudaFree(C->d_qkv);
    if (C->d_att_o) cudaFree(C->d_att_o);
    if (C->d_proj_o) cudaFree(C->d_proj_o);
    if (C->d_gate) cudaFree(C->d_gate);
    if (C->d_up) cudaFree(C->d_up);
    if (C->d_gu) cudaFree(C->d_gu);
    if (C->d_eout) cudaFree(C->d_eout);
    if (C->d_sho) cudaFree(C->d_sho);
    if (C->d_moe_w) cudaFree(C->d_moe_w);
    if (C->d_logits) cudaFree(C->d_logits);
    if (C->d_xq) cudaFree(C->d_xq);
    if (C->d_xsc) cudaFree(C->d_xsc);
    free(C);
}

static int alloc_uhg_workspace_locked(uhg_gpu_ctx_t *C, size_t tcap, size_t ocap) {
    uint32_t D = C->d_model, Hq = C->n_heads, Hkv = C->n_kv_heads, hd = C->head_dim;
    uint32_t q_dim = Hq * hd, kv_dim = Hkv * hd;
    size_t qkv_d = q_dim + 2u * kv_dim;
    size_t k_lim_max = (C->n_experts > 0) ? (C->moe_top_k <= 32 ? C->moe_top_k : 32) : 1;
    size_t pair_cap = tcap * k_lim_max;
    size_t meta_ints = 4u * tcap;
    size_t xn_rows = tcap > ocap ? tcap : ocap;

    if (cudaMalloc(&C->d_step_meta, meta_ints * sizeof(int)) != cudaSuccess ||
        cudaHostAlloc((void **)&C->h_step_pin, meta_ints * sizeof(int), cudaHostAllocDefault) != cudaSuccess ||
        cudaMalloc(&C->d_argmax, ocap * sizeof(int)) != cudaSuccess ||
        cudaHostAlloc((void **)&C->h_argmax_pin, ocap * sizeof(int), cudaHostAllocDefault) != cudaSuccess ||
        cudaMalloc(&C->d_moe_ids, pair_cap * sizeof(int)) != cudaSuccess ||
        cudaMalloc(&C->d_moe_w,   pair_cap * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&C->d_x,       tcap * D * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&C->d_xn,      xn_rows * D * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&C->d_q,       tcap * q_dim * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&C->d_k,       tcap * kv_dim * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&C->d_v,       tcap * kv_dim * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&C->d_qkv,     tcap * qkv_d * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&C->d_att_o,   tcap * q_dim * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&C->d_proj_o,  tcap * D * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&C->d_gate,    pair_cap * C->max_ffn * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&C->d_up,      pair_cap * C->max_ffn * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&C->d_gu,      pair_cap * C->max_ffn * 2u * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&C->d_eout,    pair_cap * D * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&C->d_sho,     tcap * D * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&C->d_logits,  ocap * C->vocab_size * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&C->d_xq,      (pair_cap > ocap ? pair_cap : ocap) * C->max_k_pad) != cudaSuccess ||
        cudaMalloc(&C->d_xsc,     (pair_cap > ocap ? pair_cap : ocap) * (C->max_k_pad >> 7) * sizeof(float)) != cudaSuccess) {
        cudaGetLastError();
        if (C->d_step_meta) { cudaFree(C->d_step_meta); C->d_step_meta = NULL; }
        if (C->h_step_pin) { cudaFreeHost(C->h_step_pin); C->h_step_pin = NULL; }
        if (C->d_argmax) { cudaFree(C->d_argmax); C->d_argmax = NULL; }
        if (C->h_argmax_pin) { cudaFreeHost(C->h_argmax_pin); C->h_argmax_pin = NULL; }
        if (C->d_moe_ids) { cudaFree(C->d_moe_ids); C->d_moe_ids = NULL; }
        if (C->d_moe_w) { cudaFree(C->d_moe_w); C->d_moe_w = NULL; }
        if (C->d_x) { cudaFree(C->d_x); C->d_x = NULL; }
        if (C->d_xn) { cudaFree(C->d_xn); C->d_xn = NULL; }
        if (C->d_q) { cudaFree(C->d_q); C->d_q = NULL; }
        if (C->d_k) { cudaFree(C->d_k); C->d_k = NULL; }
        if (C->d_v) { cudaFree(C->d_v); C->d_v = NULL; }
        if (C->d_qkv) { cudaFree(C->d_qkv); C->d_qkv = NULL; }
        if (C->d_att_o) { cudaFree(C->d_att_o); C->d_att_o = NULL; }
        if (C->d_proj_o) { cudaFree(C->d_proj_o); C->d_proj_o = NULL; }
        if (C->d_gate) { cudaFree(C->d_gate); C->d_gate = NULL; }
        if (C->d_up) { cudaFree(C->d_up); C->d_up = NULL; }
        if (C->d_gu) { cudaFree(C->d_gu); C->d_gu = NULL; }
        if (C->d_eout) { cudaFree(C->d_eout); C->d_eout = NULL; }
        if (C->d_sho) { cudaFree(C->d_sho); C->d_sho = NULL; }
        if (C->d_logits) { cudaFree(C->d_logits); C->d_logits = NULL; }
        if (C->d_xq) { cudaFree(C->d_xq); C->d_xq = NULL; }
        if (C->d_xsc) { cudaFree(C->d_xsc); C->d_xsc = NULL; }
        return 0;
    }
    C->tok_cap = tcap;
    C->out_cap = ocap;
    return 1;
}

extern "C" void hg_cuda_uhg_free(void *raw_ctx) {
    if (!raw_ctx) return;
    uhg_gpu_ctx_t *C = (uhg_gpu_ctx_t *)raw_ctx;
    int dev = C->dev;
    pthread_mutex_lock(&g_dev_mu[dev]);
    cudaSetDevice(dev);
    cudaStreamSynchronize(g_st[dev]);
    free_uhg_ctx_locked(C);
    pthread_mutex_unlock(&g_dev_mu[dev]);
}

extern "C" void *hg_cuda_uhg_init(const uhg_gpu_model_t *desc) {
    if (!desc || desc->head_dim > 256 || desc->n_experts > 512) return NULL;
    pthread_mutex_lock(&g_mu);
    ensure_init_locked();
    if (!g_enabled || g_n_gpus <= 0) {
        pthread_mutex_unlock(&g_mu);
        return NULL;
    }
    int dev = g_gpus[0];
    pthread_mutex_unlock(&g_mu);

    uhg_gpu_ctx_t *C = (uhg_gpu_ctx_t *)calloc(1, sizeof(uhg_gpu_ctx_t));
    if (!C) return NULL;

    pthread_mutex_lock(&g_dev_mu[dev]);
    cudaSetDevice(dev);
    C->dev = dev;
    C->max_seq = desc->max_seq;
    C->n_layers = desc->n_layers;
    C->d_model = desc->d_model;
    C->ffn_dim = desc->ffn_dim;
    C->vocab_size = desc->vocab_size;
    C->n_heads = desc->n_heads;
    C->n_kv_heads = desc->n_kv_heads;
    C->head_dim = desc->head_dim;
    C->rot_dim = desc->rot_dim;
    C->rope_style = desc->rope_style;
    C->act_kind = desc->act_kind;
    C->norm_add_one = desc->norm_add_one;
    C->tie_word_embeddings = desc->tie_word_embeddings;
    C->n_experts = desc->n_experts;
    C->moe_top_k = desc->moe_top_k;
    C->moe_ffn_dim = desc->moe_ffn_dim;
    C->norm_topk_prob = desc->norm_topk_prob;
    C->has_shared_expert = desc->has_shared_expert;
    C->shared_ffn_dim = desc->shared_ffn_dim;
    C->has_gemma2_4norms = desc->has_gemma2_4norms;
    C->rms_eps = desc->rms_eps;
    C->embed_scale = desc->embed_scale;
    C->routed_scaling_factor = desc->routed_scaling_factor;
    C->attn_softcap = desc->attn_softcap;
    C->final_softcap = desc->final_softcap;
    C->attn_scale = desc->attn_scale;
    C->max_k_pad = 128;
    C->max_r_pad = 16;

    uint32_t D = desc->d_model, Hq = desc->n_heads, Hkv = desc->n_kv_heads, hd = desc->head_dim;
    uint32_t q_dim = Hq * hd, kv_dim = Hkv * hd;
    if (!upload_f32_1d(desc->inv_freq, desc->rot_dim / 2u, &C->d_inv_freq) ||
        !upload_f32_1d(desc->final_norm, D, &C->d_final_norm) ||
        !upload_f32_1d(desc->lm_head_bias, desc->vocab_size, &C->d_lm_head_bias) ||
        !upload_dev_mat(C, &desc->embed_tokens, &C->embed_tokens)) {
        free_uhg_ctx_locked(C);
        pthread_mutex_unlock(&g_dev_mu[dev]);
        return NULL;
    }
    if (desc->tie_word_embeddings) {
        C->lm_head = C->embed_tokens;
    } else if (!upload_dev_mat(C, &desc->lm_head, &C->lm_head)) {
        free_uhg_ctx_locked(C);
        pthread_mutex_unlock(&g_dev_mu[dev]);
        return NULL;
    }

    C->layers = (dev_uhg_layer_t *)calloc(desc->n_layers, sizeof(dev_uhg_layer_t));
    if (!C->layers) { free_uhg_ctx_locked(C); pthread_mutex_unlock(&g_dev_mu[dev]); return NULL; }

    size_t kv_bytes = (size_t)desc->max_seq * (size_t)kv_dim * sizeof(uint16_t);
    for (uint32_t l = 0; l < desc->n_layers; l++) {
        const uhg_gpu_layer_t *SL = &desc->layers[l];
        dev_uhg_layer_t *DL = &C->layers[l];
        DL->q_norm_per_head = SL->q_norm_per_head;
        size_t qn_len = SL->q_norm_per_head ? hd : q_dim;
        size_t kn_len = SL->q_norm_per_head ? hd : kv_dim;
        if (!upload_f32_1d(SL->in_norm, D, &DL->d_in_norm) ||
            !upload_f32_1d(SL->post_attn_norm, D, &DL->d_post_attn_norm) ||
            !upload_f32_1d(SL->pre_ffn_norm, D, &DL->d_pre_ffn_norm) ||
            !upload_f32_1d(SL->post_ffn_norm, D, &DL->d_post_ffn_norm) ||
            !upload_f32_1d(SL->q_bias, q_dim, &DL->d_q_bias) ||
            !upload_f32_1d(SL->k_bias, kv_dim, &DL->d_k_bias) ||
            !upload_f32_1d(SL->v_bias, kv_dim, &DL->d_v_bias) ||
            !upload_f32_1d(SL->o_bias, D, &DL->d_o_bias) ||
            !upload_f32_1d(SL->q_norm, qn_len, &DL->d_q_norm) ||
            !upload_f32_1d(SL->k_norm, kn_len, &DL->d_k_norm) ||
            !upload_dev_mat(C, &SL->q_proj, &DL->q_proj) ||
            !upload_dev_mat(C, &SL->k_proj, &DL->k_proj) ||
            !upload_dev_mat(C, &SL->v_proj, &DL->v_proj) ||
            !upload_dev_mat(C, &SL->qkv_proj, &DL->qkv_proj) ||
            !upload_dev_mat(C, &SL->o_proj, &DL->o_proj)) {
            free_uhg_ctx_locked(C);
            pthread_mutex_unlock(&g_dev_mu[dev]);
            return NULL;
        }
        if (desc->n_experts == 0) {
            if (!upload_dev_mat(C, &SL->gate_proj, &DL->gate_proj) ||
                !upload_dev_mat(C, &SL->up_proj, &DL->up_proj) ||
                !upload_dev_mat(C, &SL->gate_up_proj, &DL->gate_up_proj) ||
                !upload_dev_mat(C, &SL->down_proj, &DL->down_proj)) {
                free_uhg_ctx_locked(C);
                pthread_mutex_unlock(&g_dev_mu[dev]);
                return NULL;
            }
        } else {
            if (!upload_f32_1d(SL->router_w, (size_t)desc->n_experts * D, &DL->d_router_w) ||
                !upload_f32_1d(SL->router_bias, desc->n_experts, &DL->d_router_bias) ||
                !upload_f32_1d(SL->shared_gate_w, D, &DL->d_shared_gate_w)) {
                free_uhg_ctx_locked(C);
                pthread_mutex_unlock(&g_dev_mu[dev]);
                return NULL;
            }
            DL->experts = (dev_uhg_exp_t *)calloc(desc->n_experts, sizeof(dev_uhg_exp_t));
            if (!DL->experts) { free_uhg_ctx_locked(C); pthread_mutex_unlock(&g_dev_mu[dev]); return NULL; }
            for (uint32_t e = 0; e < desc->n_experts; e++) {
                if (!upload_dev_mat(C, &SL->experts[e].gate, &DL->experts[e].gate) ||
                    !upload_dev_mat(C, &SL->experts[e].up, &DL->experts[e].up) ||
                    !upload_dev_mat(C, &SL->experts[e].down, &DL->experts[e].down) ||
                    !upload_dev_mat(C, &SL->experts[e].gate_up, &DL->experts[e].gate_up)) {
                    free_uhg_ctx_locked(C);
                    pthread_mutex_unlock(&g_dev_mu[dev]);
                    return NULL;
                }
            }
            size_t exp_tbl_b = (size_t)desc->n_experts * sizeof(dev_uhg_exp_t);
            if (cudaMalloc(&DL->d_experts, exp_tbl_b) != cudaSuccess) {
                cudaGetLastError();
                free_uhg_ctx_locked(C);
                pthread_mutex_unlock(&g_dev_mu[dev]);
                return NULL;
            }
            cudaMemcpy(DL->d_experts, DL->experts, exp_tbl_b, cudaMemcpyHostToDevice);
            if (desc->has_shared_expert) {
                if (!upload_dev_mat(C, &SL->shared_exp.gate, &DL->shared_exp.gate) ||
                    !upload_dev_mat(C, &SL->shared_exp.up, &DL->shared_exp.up) ||
                    !upload_dev_mat(C, &SL->shared_exp.down, &DL->shared_exp.down) ||
                    !upload_dev_mat(C, &SL->shared_exp.gate_up, &DL->shared_exp.gate_up)) {
                    free_uhg_ctx_locked(C);
                    pthread_mutex_unlock(&g_dev_mu[dev]);
                    return NULL;
                }
            }
        }
        if (cudaMalloc(&DL->d_k_cache, kv_bytes) != cudaSuccess ||
            cudaMalloc(&DL->d_v_cache, kv_bytes) != cudaSuccess) {
            cudaGetLastError();
            free_uhg_ctx_locked(C);
            pthread_mutex_unlock(&g_dev_mu[dev]);
            return NULL;
        }
    }

    size_t max_ffn = desc->ffn_dim;
    if (desc->moe_ffn_dim > max_ffn) max_ffn = desc->moe_ffn_dim;
    if (desc->shared_ffn_dim > max_ffn) max_ffn = desc->shared_ffn_dim;
    if (max_ffn < 256) max_ffn = 256;
    C->max_ffn = max_ffn;
    const char *cg_env = getenv("CLOVER_DISABLE_CUDA_GRAPH");
    C->use_cuda_graphs = (cg_env && strcmp(cg_env, "1") == 0) ? 0 : 1;

    size_t pref_tcap = (desc->n_experts > 0) ? 256u : 1024u;
    if (!alloc_uhg_workspace_locked(C, pref_tcap, 64u) &&
        !alloc_uhg_workspace_locked(C, 128u, 16u)) {
        free_uhg_ctx_locked(C);
        pthread_mutex_unlock(&g_dev_mu[dev]);
        return NULL;
    }

    static const int8_t lut16[16] = {-127,-96,-75,-58,-44,-31,-18,-6,6,18,31,44,58,75,96,127};
    cudaMemcpyToSymbol(c_lut16_acc, lut16, 16);
    C->active = 1;
    pthread_mutex_unlock(&g_dev_mu[dev]);
    return (void *)C;
}

/*
 * Emit all GPU stream operations for one `(T, slot_stride, n_out)` forward wave.
 * Uses ONLY fixed device/pinned pointers so the entire `595+`-kernel chain (including H2D/D2H DMAs!)
 * can be captured into a single `cudaGraphExec_t` and replayed in ONE driver call!
 */
static void emit_uhg_slotted_ops(
    uhg_gpu_ctx_t *C, int T, int slot_stride, int n_out, int do_argmax, cudaStream_t st
) {
    uint32_t D = C->d_model, Hq = C->n_heads, Hkv = C->n_kv_heads, hd = C->head_dim;
    uint32_t q_dim = Hq * hd, kv_dim = Hkv * hd;
    int *d_ids      = C->d_step_meta;
    int *d_slots    = C->d_step_meta + T;
    int *d_pos      = C->d_step_meta + 2 * T;
    int *d_out_rows = C->d_step_meta + 3 * T;
    size_t meta_b   = (size_t)(3 * T + n_out) * sizeof(int);

    cudaMemcpyAsync(C->d_step_meta, C->h_step_pin, meta_b, cudaMemcpyHostToDevice, st);

    uint32_t nb_emb = C->embed_tokens.k_pad >> 7;
    k_uhg_embed<<<dim3(nb_emb, (unsigned int)T), 128, 0, st>>>(
        d_ids, T,
        C->embed_tokens.d_tiles, C->embed_tokens.d_scales, C->embed_tokens.d_pre_diag,
        C->embed_tokens.r_orig, C->embed_tokens.k_pad, C->embed_tokens.bits,
        D, C->embed_scale, C->d_x
    );

    int td_elems = T * (int)D;
    for (uint32_t l = 0; l < C->n_layers; l++) {
        dev_uhg_layer_t *L = &C->layers[l];
        k_uhg_rmsnorm<<<T, 256, 0, st>>>(C->d_x, L->d_in_norm, C->d_xn, (int)D, C->rms_eps, (int)C->norm_add_one);

        if (L->qkv_proj.present) {
            uhg_dev_linear(C, &L->qkv_proj, C->d_xn, NULL, C->d_qkv, T, st);
            int tot_qkv = T * (int)(q_dim + 2u * kv_dim);
            k_uhg_split_qkv<<<(tot_qkv + 255) / 256, 256, 0, st>>>(
                C->d_qkv, C->d_q, C->d_k, C->d_v, T, (int)q_dim, (int)kv_dim
            );
        } else {
            uhg_dev_linear(C, &L->q_proj, C->d_xn, L->d_q_bias, C->d_q, T, st);
            uhg_dev_linear(C, &L->k_proj, C->d_xn, L->d_k_bias, C->d_k, T, st);
            uhg_dev_linear(C, &L->v_proj, C->d_xn, L->d_v_bias, C->d_v, T, st);
        }

        if (L->d_q_norm && !L->q_norm_per_head) {
            k_uhg_rmsnorm<<<T, 256, 0, st>>>(C->d_q, L->d_q_norm, C->d_q, (int)q_dim, C->rms_eps, (int)C->norm_add_one);
        }
        if (L->d_k_norm && !L->q_norm_per_head) {
            k_uhg_rmsnorm<<<T, 256, 0, st>>>(C->d_k, L->d_k_norm, C->d_k, (int)kv_dim, C->rms_eps, (int)C->norm_add_one);
        }

        k_uhg_qknorm_rope_kv_slotted<<<dim3(Hq + Hkv, (unsigned int)T), 128, 0, st>>>(
            C->d_q, C->d_k, C->d_v,
            L->d_q_norm, L->d_k_norm, L->q_norm_per_head,
            C->d_inv_freq, L->d_k_cache, L->d_v_cache,
            d_slots, d_pos, slot_stride, (int)Hq, (int)Hkv, (int)hd, (int)C->rot_dim,
            (int)C->rope_style, C->rms_eps, (int)C->norm_add_one
        );

        k_uhg_gqa_attn_slotted<<<dim3(Hq, (unsigned int)T), 128, 0, st>>>(
            C->d_q, L->d_k_cache, L->d_v_cache, C->d_att_o,
            d_slots, d_pos, slot_stride, (int)Hq, (int)Hkv, (int)hd, C->attn_scale, C->attn_softcap
        );

        uhg_dev_linear(C, &L->o_proj, C->d_att_o, L->d_o_bias, C->d_proj_o, T, st);
        if (C->has_gemma2_4norms && L->d_post_attn_norm) {
            k_uhg_rmsnorm<<<T, 256, 0, st>>>(C->d_proj_o, L->d_post_attn_norm, C->d_proj_o, (int)D, C->rms_eps, (int)C->norm_add_one);
        }
        k_uhg_add_scaled<<<(td_elems + 255) / 256, 256, 0, st>>>(C->d_x, C->d_proj_o, 1.0f, td_elems);

        const float *d_ffn_ln = (C->has_gemma2_4norms && L->d_pre_ffn_norm) ? L->d_pre_ffn_norm : L->d_post_attn_norm;
        if (d_ffn_ln) {
            k_uhg_rmsnorm<<<T, 256, 0, st>>>(C->d_x, d_ffn_ln, C->d_xn, (int)D, C->rms_eps, (int)C->norm_add_one);
        } else {
            cudaMemcpyAsync(C->d_xn, C->d_x, (size_t)td_elems * sizeof(float), cudaMemcpyDeviceToDevice, st);
        }

        if (C->n_experts == 0) {
            dev_uhg_exp_t dex = {L->gate_proj, L->up_proj, L->down_proj, L->gate_up_proj};
            uhg_dev_mlp(C, &dex, C->d_xn, C->d_proj_o, T, C->ffn_dim, st);
        } else {
            int k_lim = C->moe_top_k <= 32 ? (int)C->moe_top_k : 32;
            int n_pairs = T * k_lim;
            uint32_t m_ffn = C->moe_ffn_dim;
            uint32_t d_kpad = ((D + 127u) & ~127u);
            uint32_t ffn_kpad = ((m_ffn + 127u) & ~127u);
            uint32_t ffn_rpad = ((m_ffn + 15u) & ~15u);
            uint32_t gu_rpad  = ((m_ffn * 2u + 15u) & ~15u);
            uint32_t d_rpad   = ((D + 15u) & ~15u);

            k_uhg_moe_router<<<T, 256, 0, st>>>(
                C->d_xn, L->d_router_w, L->d_router_bias, (int)C->n_experts, (int)D,
                k_lim, (int)C->norm_topk_prob, C->routed_scaling_factor,
                C->d_moe_ids, C->d_moe_w
            );

            if (L->experts[0].gate_up.present) {
                k_uhg_moe_ind_rot_quant<<<dim3(d_kpad >> 7, (unsigned int)n_pairs), 128, 0, st>>>(
                    C->d_xn, 0, L->d_experts, C->d_moe_ids, k_lim, 3, (int)D, (int)d_kpad,
                    C->d_xq, C->d_xsc
                );
                k_uhg_moe_ind_linear<<<dim3(gu_rpad >> 4, (unsigned int)n_pairs), 128, 0, st>>>(
                    L->d_experts, C->d_moe_ids, C->d_moe_w, k_lim, 3, 0,
                    C->d_xq, C->d_xsc, C->d_gu
                );
                int tot_m = n_pairs * (int)m_ffn;
                k_uhg_fused_glu<<<(tot_m + 255) / 256, 256, 0, st>>>(
                    C->d_gu, C->d_gate, n_pairs, (int)m_ffn, C->act_kind
                );
            } else {
                k_uhg_moe_ind_rot_quant<<<dim3(d_kpad >> 7, (unsigned int)n_pairs), 128, 0, st>>>(
                    C->d_xn, 0, L->d_experts, C->d_moe_ids, k_lim, 0, (int)D, (int)d_kpad,
                    C->d_xq, C->d_xsc
                );
                k_uhg_moe_ind_linear<<<dim3(ffn_rpad >> 4, (unsigned int)n_pairs), 128, 0, st>>>(
                    L->d_experts, C->d_moe_ids, C->d_moe_w, k_lim, 0, 0,
                    C->d_xq, C->d_xsc, C->d_gate
                );
                k_uhg_moe_ind_rot_quant<<<dim3(d_kpad >> 7, (unsigned int)n_pairs), 128, 0, st>>>(
                    C->d_xn, 0, L->d_experts, C->d_moe_ids, k_lim, 1, (int)D, (int)d_kpad,
                    C->d_xq, C->d_xsc
                );
                k_uhg_moe_ind_linear<<<dim3(ffn_rpad >> 4, (unsigned int)n_pairs), 128, 0, st>>>(
                    L->d_experts, C->d_moe_ids, C->d_moe_w, k_lim, 1, 0,
                    C->d_xq, C->d_xsc, C->d_up
                );
                int tot_m = n_pairs * (int)m_ffn;
                k_uhg_glu<<<(tot_m + 255) / 256, 256, 0, st>>>(
                    C->d_gate, C->d_up, tot_m, C->act_kind
                );
            }

            k_uhg_moe_ind_rot_quant<<<dim3(ffn_kpad >> 7, (unsigned int)n_pairs), 128, 0, st>>>(
                C->d_gate, 1, L->d_experts, C->d_moe_ids, k_lim, 2, (int)m_ffn, (int)ffn_kpad,
                C->d_xq, C->d_xsc
            );
            k_uhg_moe_ind_linear<<<dim3(d_rpad >> 4, (unsigned int)n_pairs), 128, 0, st>>>(
                L->d_experts, C->d_moe_ids, C->d_moe_w, k_lim, 2, 1,
                C->d_xq, C->d_xsc, C->d_eout
            );
            k_uhg_moe_reduce_det<<<(td_elems + 255) / 256, 256, 0, st>>>(
                C->d_eout, C->d_proj_o, T, k_lim, (int)D
            );

            if (C->has_shared_expert) {
                uhg_dev_mlp(C, &L->shared_exp, C->d_xn, C->d_sho, T, C->shared_ffn_dim, st);
                if (!L->d_shared_gate_w) {
                    k_uhg_add_scaled<<<(td_elems + 255) / 256, 256, 0, st>>>(C->d_proj_o, C->d_sho, 1.0f, td_elems);
                } else {
                    k_uhg_shared_gate_add<<<T, 256, 0, st>>>(
                        C->d_proj_o, C->d_sho, C->d_xn, L->d_shared_gate_w, T, (int)D
                    );
                }
            }
        }

        if (C->has_gemma2_4norms && L->d_post_ffn_norm) {
            k_uhg_rmsnorm<<<T, 256, 0, st>>>(C->d_proj_o, L->d_post_ffn_norm, C->d_proj_o, (int)D, C->rms_eps, (int)C->norm_add_one);
        }
        k_uhg_add_scaled<<<(td_elems + 255) / 256, 256, 0, st>>>(C->d_x, C->d_proj_o, 1.0f, td_elems);
    }

    if (n_out > 0) {
        k_uhg_gather_rmsnorm<<<n_out, 256, 0, st>>>(
            C->d_x, d_out_rows, C->d_final_norm, C->d_xn,
            (int)D, C->rms_eps, (int)C->norm_add_one
        );
        uhg_dev_linear(C, &C->lm_head, C->d_xn, C->d_lm_head_bias, C->d_logits, n_out, st);
        if (C->final_softcap > 0.0f) {
            int tot_v = n_out * (int)C->vocab_size;
            k_uhg_softcap<<<(tot_v + 255) / 256, 256, 0, st>>>(C->d_logits, tot_v, C->final_softcap);
        }
        if (do_argmax) {
            k_argmax_f32_batched<<<n_out, 256, 0, st>>>(C->d_logits, (int)C->vocab_size, C->d_argmax);
            cudaMemcpyAsync(C->h_argmax_pin, C->d_argmax, (size_t)n_out * sizeof(int), cudaMemcpyDeviceToHost, st);
        }
    }
}

static int uhg_gpu_step_wave(
    uhg_gpu_ctx_t *C,
    const int *h_ids, const int *h_slots, const int *h_pos, int T, int slot_stride,
    const int *h_out_rows, int n_out, int *h_out_argmax, float *h_out_logits
) {
    int dev = C->dev;
    pthread_mutex_lock(&g_dev_mu[dev]);
    cudaSetDevice(dev);
    cudaStream_t st = g_st[dev];

    memcpy(C->h_step_pin,             h_ids,   (size_t)T * sizeof(int));
    memcpy(C->h_step_pin + T,         h_slots, (size_t)T * sizeof(int));
    memcpy(C->h_step_pin + 2 * T,     h_pos,   (size_t)T * sizeof(int));
    if (n_out > 0 && h_out_rows) {
        memcpy(C->h_step_pin + 3 * T, h_out_rows, (size_t)n_out * sizeof(int));
    }

    int do_argmax = (h_out_argmax != NULL && n_out > 0) ? 1 : 0;
    int used_graph = 0;

#ifndef __HIP_PLATFORM_AMD__
    if (C->use_cuda_graphs && do_argmax && !h_out_logits && T == n_out && T <= (int)C->out_cap) {
        uhg_graph_slot_t *gs = NULL;
        int free_i = -1;
        for (int i = 0; i < 8; i++) {
            if ((C->graphs[i].ready || C->graphs[i].warmup_done) &&
                C->graphs[i].T == T && C->graphs[i].slot_stride == slot_stride) {
                gs = &C->graphs[i];
                break;
            }
            if (free_i < 0 && !C->graphs[i].ready && !C->graphs[i].warmup_done) free_i = i;
        }
        if (!gs && free_i >= 0) {
            gs = &C->graphs[free_i];
            gs->T = T;
            gs->slot_stride = slot_stride;
        }
        if (gs) {
            if (gs->ready) {
                cudaGraphLaunch(gs->exec, st);
                used_graph = 1;
            } else if (!gs->warmup_done) {
                emit_uhg_slotted_ops(C, T, slot_stride, n_out, 1, st);
                gs->warmup_done = 1;
                used_graph = 1;
            } else {
                if (cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed) == cudaSuccess) {
                    emit_uhg_slotted_ops(C, T, slot_stride, n_out, 1, st);
                    if (cudaStreamEndCapture(st, &gs->graph) == cudaSuccess &&
                        cudaGraphInstantiate(&gs->exec, gs->graph, NULL, NULL, 0) == cudaSuccess) {
                        gs->ready = 1;
                        cudaGraphLaunch(gs->exec, st);
                        used_graph = 1;
                    } else {
                        cudaGetLastError();
                        if (gs->graph) { cudaGraphDestroy(gs->graph); gs->graph = NULL; }
                    }
                } else {
                    cudaGetLastError();
                }
            }
        }
    }
#endif

    if (!used_graph) {
        emit_uhg_slotted_ops(C, T, slot_stride, n_out, do_argmax, st);
        if (h_out_logits && n_out > 0) {
            size_t lg_b = (size_t)n_out * (size_t)C->vocab_size * sizeof(float);
            if (lg_b <= (16u << 20) && ensure_pinned_bufs_locked(dev, 256u, lg_b)) {
                cudaMemcpyAsync(g_pin_out[dev], C->d_logits, lg_b, cudaMemcpyDeviceToHost, st);
                if (cudaGetLastError() != cudaSuccess || cudaStreamSynchronize(st) != cudaSuccess) {
                    cudaGetLastError();
                    pthread_mutex_unlock(&g_dev_mu[dev]);
                    return 0;
                }
                if (do_argmax) memcpy(h_out_argmax, C->h_argmax_pin, (size_t)n_out * sizeof(int));
                memcpy(h_out_logits, g_pin_out[dev], lg_b);
                pthread_mutex_unlock(&g_dev_mu[dev]);
                return 1;
            }
            cudaMemcpyAsync(h_out_logits, C->d_logits, lg_b, cudaMemcpyDeviceToHost, st);
        }
    }

    cudaError_t lerr = cudaGetLastError();
    if (lerr != cudaSuccess || cudaStreamSynchronize(st) != cudaSuccess) {
        cudaGetLastError();
        pthread_mutex_unlock(&g_dev_mu[dev]);
        return 0;
    }
    if (do_argmax) {
        memcpy(h_out_argmax, C->h_argmax_pin, (size_t)n_out * sizeof(int));
    }
    pthread_mutex_unlock(&g_dev_mu[dev]);
    return 1;
}

extern "C" int hg_cuda_uhg_step_slotted(
    void *raw_ctx,
    const int *h_ids, const int *h_slots, const int *h_pos, int T, int slot_stride,
    const int *h_out_rows, int n_out, int *h_out_argmax, float *h_out_logits
) {
    uhg_gpu_ctx_t *C = (uhg_gpu_ctx_t *)raw_ctx;
    if (!C || !C->active || !h_ids || !h_slots || !h_pos || T <= 0 || slot_stride <= 0) return 0;
    if (n_out < 0 || (n_out > 0 && !h_out_rows)) return 0;

    int chunk = (int)C->tok_cap;
    int ocap  = (int)C->out_cap;
    if (T <= chunk && n_out <= ocap) {
        return uhg_gpu_step_wave(C, h_ids, h_slots, h_pos, T, slot_stride, h_out_rows, n_out, h_out_argmax, h_out_logits);
    }

    int *sub_rows = (n_out > 0) ? (int *)malloc((size_t)(ocap > 0 ? ocap : 1) * sizeof(int)) : NULL;
    int *sub_map  = (n_out > 0) ? (int *)malloc((size_t)(ocap > 0 ? ocap : 1) * sizeof(int)) : NULL;
    int *sub_arg  = (n_out > 0 && h_out_argmax) ? (int *)malloc((size_t)(ocap > 0 ? ocap : 1) * sizeof(int)) : NULL;
    float *sub_lg = (n_out > 0 && h_out_logits) ? (float *)malloc((size_t)(ocap > 0 ? ocap : 1) * C->vocab_size * sizeof(float)) : NULL;
    if (n_out > 0 && (!sub_rows || !sub_map || (h_out_argmax && !sub_arg) || (h_out_logits && !sub_lg))) {
        free(sub_rows); free(sub_map); free(sub_arg); free(sub_lg);
        return 0;
    }

    for (int off = 0; off < T; off += chunk) {
        int cur = (off + chunk <= T) ? chunk : (T - off);
        int matched = 0;
        for (int u = 0; u < n_out; u++) {
            if (h_out_rows[u] >= off && h_out_rows[u] < off + cur) matched++;
        }
        if (matched == 0) {
            if (!uhg_gpu_step_wave(C, h_ids + off, h_slots + off, h_pos + off, cur, slot_stride, NULL, 0, NULL, NULL)) {
                free(sub_rows); free(sub_map); free(sub_arg); free(sub_lg);
                return 0;
            }
        } else {
            /* Note: only first sub-slice runs the layer stack; if `matched > ocap`, handle extra outputs cleanly */
            int u_cursor = 0;
            int wave_ran = 0;
            while (u_cursor < n_out) {
                int cnt = 0;
                while (u_cursor < n_out && cnt < ocap) {
                    int r = h_out_rows[u_cursor];
                    if (r >= off && r < off + cur) {
                        sub_rows[cnt] = r - off;
                        sub_map[cnt]  = u_cursor;
                        cnt++;
                    }
                    u_cursor++;
                }
                if (cnt == 0) break;
                if (!wave_ran) {
                    if (!uhg_gpu_step_wave(C, h_ids + off, h_slots + off, h_pos + off, cur, slot_stride, sub_rows, cnt, sub_arg, sub_lg)) {
                        free(sub_rows); free(sub_map); free(sub_arg); free(sub_lg);
                        return 0;
                    }
                    wave_ran = 1;
                } else {
                    /* `C->d_x` already holds hidden states of `[off .. off+cur)` from `wave_ran`! */
                    int dev = C->dev;
                    pthread_mutex_lock(&g_dev_mu[dev]);
                    cudaSetDevice(dev);
                    cudaStream_t st = g_st[dev];
                    memcpy(C->h_step_pin + 3 * cur, sub_rows, (size_t)cnt * sizeof(int));
                    cudaMemcpyAsync(C->d_step_meta + 3 * cur, C->h_step_pin + 3 * cur, (size_t)cnt * sizeof(int), cudaMemcpyHostToDevice, st);
                    k_uhg_gather_rmsnorm<<<cnt, 256, 0, st>>>(C->d_x, C->d_step_meta + 3 * cur, C->d_final_norm, C->d_xn, (int)C->d_model, C->rms_eps, (int)C->norm_add_one);
                    uhg_dev_linear(C, &C->lm_head, C->d_xn, C->d_lm_head_bias, C->d_logits, cnt, st);
                    if (C->final_softcap > 0.0f) {
                        int tot_v = cnt * (int)C->vocab_size;
                        k_uhg_softcap<<<(tot_v + 255) / 256, 256, 0, st>>>(C->d_logits, tot_v, C->final_softcap);
                    }
                    if (sub_arg) {
                        k_argmax_f32_batched<<<cnt, 256, 0, st>>>(C->d_logits, (int)C->vocab_size, C->d_argmax);
                        cudaMemcpyAsync(C->h_argmax_pin, C->d_argmax, (size_t)cnt * sizeof(int), cudaMemcpyDeviceToHost, st);
                    }
                    if (sub_lg) {
                        cudaMemcpyAsync(sub_lg, C->d_logits, (size_t)cnt * C->vocab_size * sizeof(float), cudaMemcpyDeviceToHost, st);
                    }
                    cudaStreamSynchronize(st);
                    if (sub_arg) memcpy(sub_arg, C->h_argmax_pin, (size_t)cnt * sizeof(int));
                    pthread_mutex_unlock(&g_dev_mu[dev]);
                }
                for (int j = 0; j < cnt; j++) {
                    int u_orig = sub_map[j];
                    if (h_out_argmax) h_out_argmax[u_orig] = sub_arg[j];
                    if (h_out_logits) memcpy(h_out_logits + (size_t)u_orig * C->vocab_size, sub_lg + (size_t)j * C->vocab_size, C->vocab_size * sizeof(float));
                }
            }
        }
    }
    free(sub_rows); free(sub_map); free(sub_arg); free(sub_lg);
    return 1;
}

extern "C" int hg_cuda_uhg_forward(void *raw_ctx, const int *h_ids, int T, int base_pos, float *h_out_logits, int *h_out_argmax) {
    uhg_gpu_ctx_t *C = (uhg_gpu_ctx_t *)raw_ctx;
    if (!C || !C->active || !h_ids || T <= 0) return 0;
    if (T == 1) {
        int slot0 = 0, pos0 = base_pos, out0 = 0;
        return hg_cuda_uhg_step_slotted(raw_ctx, h_ids, &slot0, &pos0, 1, C->max_seq, &out0, 1, h_out_argmax, h_out_logits);
    }
    int stack_slots[256], stack_pos[256];
    int *slots = (T <= 256) ? stack_slots : (int *)malloc((size_t)T * sizeof(int));
    int *pos   = (T <= 256) ? stack_pos   : (int *)malloc((size_t)T * sizeof(int));
    if (!slots || !pos) {
        if (slots != stack_slots) free(slots);
        if (pos != stack_pos) free(pos);
        return 0;
    }
    for (int t = 0; t < T; t++) {
        slots[t] = 0;
        pos[t]   = base_pos + t;
    }
    int out_row = T - 1;
    int ok = hg_cuda_uhg_step_slotted(raw_ctx, h_ids, slots, pos, T, C->max_seq, &out_row, 1, h_out_argmax, h_out_logits);
    if (slots != stack_slots) free(slots);
    if (pos != stack_pos) free(pos);
    return ok;
}

/* ============================================================================================================
 * Model-Independent `HG` GPU Inference Engine (`hg_engine_gpu_*`)
 *   Zero hardcoded model names or dimensions — executes ANY composition of `HG_SEQ_GQA` (standard, NoPE,
 *   or gated), `HG_SEQ_GDN` (linear Gated-DeltaNet), `HG_SEQ_MAMBA2` (State-Space Mamba-2), `HG_FFN_NONE`,
 *   `HG_FFN_DENSE`, and `HG_FFN_MOE` (Top-K softmax or sigmoid+bias, standard or Latent `fc1/fc2`, SwiGLU or
 *   ReLU^2, optional gated/ungated shared expert) 100% inside GPU VRAM with CUDA Graph replay & slot isolation!
 * ============================================================================================================ */

typedef struct {
    int       present;
    uint32_t  R, K, bits;
    float    *d_pre_diag;
    uint16_t *d_scales;
    uint8_t  *d_tiles;
} dev_hg_mat_t;

typedef struct {
    uint32_t     seq_kind, ffn_kind;
    float       *d_in_ln, *d_post_ln;

    /* HG_SEQ_GQA */
    uint32_t     n_heads, n_kv_heads, head_dim, rot_dim;
    int          has_attn_gate;
    float        attn_scale;
    float       *d_qn, *d_kn;
    dev_hg_mat_t q, k, v, o;
    uint16_t    *d_k_cache, *d_v_cache;

    /* HG_SEQ_GDN / HG_SEQ_MAMBA2 */
    uint32_t     conv_channels, conv_taps;
    uint32_t     n_v_heads, n_k_heads, ssm_d_state, ssm_n_groups, norm_groups;
    uint32_t     qkv_dim, z_dim, inner_dim;
    float       *d_conv_w, *d_conv_b, *d_a_w, *d_b_w, *d_neg_exp_A, *d_dt_bias, *d_D_skip, *d_sub_norm;
    dev_hg_mat_t qkv, z, dt_proj, seq_out;
    float       *d_rec_state; /* [max_slots * state_elems_per_slot] */
    float       *d_conv_hist; /* [max_slots * (conv_taps - 1) * conv_channels] */
    size_t       rec_elems_per_slot, conv_elems_per_slot;

    /* HG_FFN_DENSE / HG_FFN_MOE */
    uint32_t     n_experts_routed, n_experts_stored, top_k;
    uint32_t     moe_in_dim, moe_ffn_dim, shared_ffn_dim;
    uint32_t     exp_stride, up_tiles_off, dn_blob_off;
    int          router_mode, up_act_mode, sh_act_mode, bf16_round, has_latent_proj;
    float        routed_scale;
    float       *d_gate_w, *d_gate_b, *d_sh_g, *d_pre_diag_up;
    uint8_t     *d_exp_base;
    dev_hg_mat_t fc1, fc2, sh_up, sh_dn;

    /* Optional Multi-Stream Hyper-Connections, GDN gate mode, PLE & QSA */
    float       *d_attn_hc_norm, *d_attn_hc_inj;
    dev_hg_mat_t attn_hc_dn, attn_hc_up;
    float       *d_mlp_hc_norm, *d_mlp_hc_inj;
    dev_hg_mat_t mlp_hc_dn, mlp_hc_up;
    int          gdn_gate_sigmoid;

    int          has_ple;
    uint32_t     ple_conv_dilation;
    float       *d_ple_norm_key, *d_ple_norm_query, *d_ple_norm_conv, *d_ple_conv_w, *d_ple_conv_hist;
    dev_hg_mat_t ple_key_proj, ple_val_proj;
    size_t       ple_hist_elems_per_slot;

    int          has_qsa_indexer;
    uint32_t     qsa_n_heads, qsa_head_dim, qsa_budget, qsa_compress_ratio, qsa_max_groups;
    float       *d_qsa_qn, *d_qsa_kn, *d_qsa_tail;
    uint16_t    *d_qsa_k_comp;
    dev_hg_mat_t qsa_qk_proj;

    /* Slot-0 System+Tools-ONLY Base Prefix Snapshot Buffers (lazy-allocated, ~145 MB total) */
    float       *d_snap_rec, *d_snap_conv, *d_snap_ple, *d_snap_qsa_tail;
    uint16_t    *d_snap_k, *d_snap_v, *d_snap_qsa_comp;

    /* T=2 MTP Speculative Verification Post-t=0 Rollback Buffers (allocated only when MTP active) */
    float       *d_ver_rec_t0, *d_ver_conv_t0, *d_ver_ple_t0, *d_ver_qsa_tail_t0;
} dev_hg_layer_t;

typedef struct {
    int slot;
    int start_t;
    int len;
    int first_pos;
} hg_slot_run_t;

/* 16-Byte Fixed-Pointer On-GPU Sampling Slot (CUDA-Graph-Invariant Greedy + Top-64/Top-P/Temp) */
typedef struct {
    float    temperature;
    float    top_p;
    uint64_t rng_seed;
} hg_sample_params_t;

#ifndef __HIP_PLATFORM_AMD__
typedef struct {
    int             warmup_done;
    int             ready;
    int             T;
    int             n_runs;
    int             slot_stride;
    int             qsa_mode;
    cudaGraph_t     graph;
    cudaGraphExec_t exec;
} hg_graph_slot_t;
#endif

typedef struct {
    int             present;
    float          *d_pre_fce;        /* [d_model] */
    float          *d_pre_fch;        /* [hc_count * d_model] */
    dev_hg_mat_t    fce;              /* [d_model, d_model] */
    dev_hg_mat_t    fch;              /* [d_model, d_model] */
    dev_hg_layer_t  layer;            /* 1 QSA + MoE layer */
    float          *d_final_hc_norm;  /* [hc_count * d_model] */
    dev_hg_mat_t    final_hc_dn;
    dev_hg_mat_t    final_hc_up;
    float          *d_prev_x_hc;      /* [2 * hc_count * d_model] */
    float          *d_snap_prev_x_hc; /* [2 * hc_count * d_model] */
    float          *d_hid_in;         /* [2 * hc_count * d_model] */
    int             valid_len;
    int             pending_cnt;
    int             pending_tok0;
    int             snap_valid_len;
    int             snap_pending_cnt;
    int             snap_pending_tok0;
    int             sess_valid_len;
    int             sess_pending_cnt;
    int             sess_pending_tok0;
#ifndef __HIP_PLATFORM_AMD__
    hg_graph_slot_t graphs[4];
#endif
} dev_hg_mtp_t;

typedef struct hg_engine_gpu_ctx_s {
    int             active;
    int             dev;
    int             has_emb, has_head;
    int             n_stages;
    struct hg_engine_gpu_ctx_s *stages[8];
    float          *h_pipe_in, *h_pipe_out;

    int             n_layers, max_seq, max_slots, use_cuda_graphs, bf16_round;
    int             snap_len, snap_kv_cap, multi_slot_dirty;
    uint32_t        d_model, vocab_size, hc_count, hc_lowrank;
    float           rms_eps;
    float          *d_norm_w, *d_inv_freq;
    float          *d_final_hc_norm;
    dev_hg_mat_t    final_hc_dn, final_hc_up;
    hg_ple_lookup_fn ple_lookup_cb;
    void           *ple_user_ctx;
    int             any_ple_in_stage, max_pos_hint;
    dev_hg_mat_t    emb_mat, lm_mat;
    dev_hg_layer_t *layers;

    size_t          tok_cap, out_cap, max_top_k, max_k;
    int            *d_step_meta, *h_step_pin;
    int            *d_argmax, *h_argmax_pin;
    hg_sample_params_t *d_sample_params, *h_sample_pin;
    float          *d_sample_cand_v;
    int            *d_sample_cand_i;
    hg_sample_params_t  next_sample;
    int                 has_pending_sample;
    int                 in_mtp_verify;
    dev_hg_mtp_t        mtp;
    float          *d_ple_in, *h_ple_pin;
    float          *d_hc_normed, *d_hc_low, *d_hc_up_out, *d_hc_inj_w;
    float          *d_qsa_qk_buf;
    int            *d_qsa_sel_idx;

    float          *d_x, *d_u, *d_qkv_buf, *d_conv_act, *d_z_buf, *d_seq_mid, *d_seq_y, *d_branch_o;
    float          *d_g_val, *d_beta_val;
    float          *d_k_buf, *d_v_buf;
    float          *d_lat_in;
    int            *d_pair_tok, *d_pair_slot;
    int            *d_moe_sorted_p, *d_moe_bkt_slot, *d_moe_bkt_off, *d_moe_bkt_cnt, *d_moe_num_bkts;
    size_t          moe_bkt_cap;
    void           *p_sess_buf;
    size_t          sess_buf_bytes;
    int             sess_buf_in_host, sess_snap_len, sess_kv_dirty, sess_rope_delta;
    float          *d_pair_w, *d_moe_hid, *d_eout, *d_moe_acc, *d_moe_out, *d_sh_hid, *d_sh_out;
    float          *d_attn_split;
    float          *d_logits;
    int8_t         *d_xq, *d_zq;
    float          *d_xsc, *d_zsc;
    int             has_conscience_lora;
    int             conscience_rank;
    float           conscience_scale;
    float          *d_conscience_ln_w;
    float          *d_conscience_ln_b;
    float          *d_conscience_a;
    float          *d_conscience_b;
    float          *d_soft_in;           /* [4096 * d_model] Thalamic L0_in / native vision soft embeddings */
    int             n_soft_in;
    int            *d_mrope_pos3;        /* [tok_cap * 3] per-wave 3D M-RoPE [pos_t, pos_h, pos_w] */
    int            *d_slot_rope_delta;   /* [max_slots] persistent post-image RoPE offset */
    int            *h_mrope_user_pos3;   /* optional host staging [h_mrope_user_len * 3] for multi-wave prefill */
    int             h_mrope_user_len;
    int             snap_rope_delta;
    float          *d_l39_last;          /* [d_model] CUDA-Graph-safe last L39_out (C->d_u) state */
#ifndef __HIP_PLATFORM_AMD__
    hg_graph_slot_t graphs[8];
#endif
} hg_engine_gpu_ctx_t;

/* Int32-2048 FWHT-128 activation quantizer (100% dimension-parametric!) */
__global__ void k_hg_int32_rot_quant(
    const float * __restrict__ d_x, const float * __restrict__ d_pre_diag,
    int T, int K, int8_t * __restrict__ X_q, float * __restrict__ X_sc
) {
    int b = blockIdx.x, t = blockIdx.y, tid = threadIdx.x;
    int nb = K >> 7;
    if (b >= nb || t >= T) return;

    __shared__ float s_wmax[4];
    __shared__ int32_t s_iv[128];

    int col = b * 128 + tid;
    float val = __ldg(&d_x[(size_t)t * (size_t)K + (size_t)col]) * __ldg(&d_pre_diag[col]);
    float max_abs = d_block_max128(fabsf(val), tid, s_wmax);
    if (max_abs < 1e-12f || !isfinite(max_abs)) {
        if (tid == 0) X_sc[(size_t)t * nb + b] = 0.0f;
        X_q[(size_t)t * K + col] = 0;
        return;
    }

    float in_sc = max_abs * (1.0f / 2048.0f);
    int32_t iv = (int32_t)rintf(fminf(2048.0f, fmaxf(-2048.0f, val * (2048.0f / max_abs))));
    int lane = tid & 31, wid = tid >> 5;
    #pragma unroll
    for (int h = 1; h < 32; h <<= 1) {
        #ifdef __HIP_PLATFORM_AMD__
        int32_t p = __shfl_xor(iv, h, 32);
        #else
        int32_t p = __shfl_xor_sync(0xffffffffu, iv, h);
        #endif
        iv = ((lane & h) == 0) ? (iv + p) : (p - iv);
    }
    s_iv[tid] = iv;
    __syncthreads();
    int32_t a0 = s_iv[lane], a1 = s_iv[lane + 32], a2 = s_iv[lane + 64], a3 = s_iv[lane + 96];
    int32_t b0 = a0 + a1, b1 = a0 - a1, b2 = a2 + a3, b3 = a2 - a3;
    int32_t rv = (wid == 0) ? (b0 + b2) : ((wid == 1) ? (b1 + b3) : ((wid == 2) ? (b0 - b2) : (b1 - b3)));

    int32_t max_rot = (int32_t)d_block_max128((float)(rv < 0 ? -rv : rv), tid, s_wmax);
    if (max_rot == 0) {
        if (tid == 0) X_sc[(size_t)t * nb + b] = 0.0f;
        X_q[(size_t)t * K + col] = 0;
    } else {
        if (tid == 0) X_sc[(size_t)t * nb + b] = (in_sc * (float)max_rot) * (0.08838834764831845f / 127.0f);
        X_q[(size_t)t * K + col] = (int8_t)rintf(fminf(127.0f, fmaxf(-127.0f, (float)rv * (127.0f / (float)max_rot))));
    }
}

__global__ void k_hg_embed_generic(
    const int * __restrict__ d_ids, int T,
    const uint8_t * __restrict__ d_tiles, const uint16_t * __restrict__ d_scales, const float * __restrict__ d_pre_diag,
    const float * __restrict__ d_soft_in, int n_soft_in,
    uint32_t vocab_size, uint32_t D, uint32_t bits, int bf16_round, float * __restrict__ out_x
) {
    int b = blockIdx.x, t = blockIdx.y, tid = threadIdx.x;
    int nb = (int)(D >> 7);
    if (b >= nb || t >= T) return;
    int id = d_ids[t];
    if (id < 0) {
        int s_idx = -1 - id;
        float sv = (d_soft_in != NULL && s_idx >= 0 && s_idx < n_soft_in)
            ? d_soft_in[(size_t)s_idx * D + b * 128 + tid]
            : 0.0f;
        if (bf16_round) sv = d_bf16_round(sv);
        out_x[(size_t)t * D + b * 128 + tid] = sv;
        return;
    }
    if ((uint32_t)id >= vocab_size) id = 0;
    int rg = id >> 4, r = id & 15;
    size_t bstride = (bits == 8u) ? 2048u : ((bits == 2u) ? 512u : 1024u);
    const uint8_t *wb = d_tiles + ((size_t)rg * (size_t)nb + (size_t)b) * bstride;
    float sc = d_fp16_f32(d_scales[((size_t)rg * (size_t)nb + (size_t)b) * 16u + r]);

    __shared__ float s_v[128];
    float val = 0.0f;
    if (bits == 8u) {
        int s = tid >> 2, j = tid & 3;
        val = (float)((int)wb[s * 64 + r * 4 + j] - 128) * sc;
    } else {
        int s = tid >> 3, rem = tid & 7, j = rem & 3;
        uint8_t pk = wb[s * 64 + r * 4 + j];
        uint8_t idx = (rem < 4) ? (pk & 0x0Fu) : (pk >> 4);
        val = (float)c_lut16_acc[idx] * sc;
    }
    float out_v = (d_fwht128_1block(val, tid, s_v) * 0.08838834764831845f) * d_pre_diag[b * 128 + tid];
    if (bf16_round) out_v = d_bf16_round(out_v);
    out_x[(size_t)t * D + b * 128 + tid] = out_v;
}

__global__ void k_hg_rmsnorm_generic(
    const float * __restrict__ x, const float * __restrict__ w, float * __restrict__ out,
    int D, float eps, int bf16_round
) {
    int t = blockIdx.x, tid = threadIdx.x;
    const float *xt = x + (size_t)t * D;
    float *ot = out + (size_t)t * D;
    __shared__ float s_wsum[8];
    float ss = 0.0f;
    for (int i = tid; i < D; i += 256) { float v = xt[i]; ss += v * v; }
    float inv = rsqrtf(d_block_sum256(ss, tid, s_wsum) * (1.0f / (float)D) + eps);
    if (bf16_round) {
        for (int i = tid; i < D; i += 256) ot[i] = d_bf16_round(d_bf16_round(xt[i] * inv) * w[i]);
    } else {
        for (int i = tid; i < D; i += 256) ot[i] = (xt[i] * inv) * w[i];
    }
}

__global__ void k_hg_gather_rmsnorm_generic(
    const float * __restrict__ x, const int * __restrict__ d_out_rows,
    const float * __restrict__ w, float * __restrict__ out,
    int D, float eps, int bf16_round
) {
    int u = blockIdx.x, tid = threadIdx.x;
    const float *xt = x + (size_t)d_out_rows[u] * D;
    float *ot = out + (size_t)u * D;
    __shared__ float s_wsum[8];
    float ss = 0.0f;
    for (int i = tid; i < D; i += 256) { float v = xt[i]; ss += v * v; }
    float inv = rsqrtf(d_block_sum256(ss, tid, s_wsum) * (1.0f / (float)D) + eps);
    if (bf16_round) {
        for (int i = tid; i < D; i += 256) ot[i] = d_bf16_round(d_bf16_round(xt[i] * inv) * w[i]);
    } else {
        for (int i = tid; i < D; i += 256) ot[i] = (xt[i] * inv) * w[i];
    }
}

__global__ void k_hg_add_residual(float * __restrict__ dst, const float * __restrict__ src, int n, int bf16_round) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = dst[i] + src[i];
        dst[i] = bf16_round ? d_bf16_round(v) : v;
    }
}

__global__ void k_hg_round_bf16_inplace(float * __restrict__ v, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) v[i] = d_bf16_round(v[i]);
}

__global__ void k_hg_add_bf16_pair(float * __restrict__ dst, const float * __restrict__ a, const float * __restrict__ b, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float comb = d_bf16_round(a[i] + b[i]);
        dst[i] = d_bf16_round(dst[i] + comb);
    }
}

/* Generic 4-Tap Causal Depthwise Conv1D + SiLU (`in_stride` & `in_col_off` handle both standalone QKV and Mamba ZXBC!) */
__global__ void k_hg_conv1d_4tap_slotted(
    const float * __restrict__ raw_in, int in_stride, int in_col_off, int conv_ch,
    const float * __restrict__ conv_w, const float * __restrict__ conv_b,
    const float * __restrict__ conv_hist, const int * __restrict__ d_slots, const int * __restrict__ d_pos,
    int T, int bf16_round, float * __restrict__ conv_out
) {
    int c = blockIdx.x * 256 + threadIdx.x;
    int t = blockIdx.y;
    if (c >= conv_ch || t >= T) return;

    int slot = d_slots[t];
    int pos  = d_pos[t];
    int local_idx = 0;
    while (local_idx < 3 && (t - 1 - local_idx) >= 0 && d_slots[t - 1 - local_idx] == slot) local_idx++;

    const float *cw = conv_w + (size_t)c * 4u;
    float acc = conv_b ? conv_b[c] : 0.0f;
    #pragma unroll
    for (int tap = 0; tap < 4; tap++) {
        int rel = tap - 3;
        if (pos + rel >= 0) {
            if (t + rel >= 0 && d_slots[t + rel] == slot) {
                acc += raw_in[(size_t)(t + rel) * (size_t)in_stride + in_col_off + c] * cw[tap];
            } else {
                int h_idx = 3 + rel + local_idx;
                if (h_idx >= 0 && h_idx < 3) {
                    acc += conv_hist[((size_t)slot * 3u + (size_t)h_idx) * (size_t)conv_ch + c] * cw[tap];
                }
            }
        }
    }
    if (bf16_round) acc = d_bf16_round(acc);
    float silu = acc / (1.0f + expf(-acc));
    conv_out[(size_t)t * (size_t)conv_ch + c] = bf16_round ? d_bf16_round(silu) : silu;
}

__global__ void k_hg_update_conv_hist(
    const float * __restrict__ raw_in, int in_stride, int in_col_off, int conv_ch,
    float * __restrict__ conv_hist, const hg_slot_run_t * __restrict__ runs, int n_runs
) {
    int c = blockIdx.x * 256 + threadIdx.x;
    int ri = blockIdx.y;
    if (c >= conv_ch || ri >= n_runs) return;

    hg_slot_run_t run = runs[ri];
    float *hc = conv_hist + (size_t)run.slot * 3u * (size_t)conv_ch;
    float h0 = (run.first_pos == 0) ? 0.0f : hc[0 * conv_ch + c];
    float h1 = (run.first_pos == 0) ? 0.0f : hc[1 * conv_ch + c];
    float h2 = (run.first_pos == 0) ? 0.0f : hc[2 * conv_ch + c];

    if (run.len >= 3) {
        int s = run.start_t + run.len - 3;
        h0 = raw_in[(size_t)(s + 0) * (size_t)in_stride + in_col_off + c];
        h1 = raw_in[(size_t)(s + 1) * (size_t)in_stride + in_col_off + c];
        h2 = raw_in[(size_t)(s + 2) * (size_t)in_stride + in_col_off + c];
    } else if (run.len == 2) {
        h0 = h2;
        h1 = raw_in[(size_t)(run.start_t + 0) * (size_t)in_stride + in_col_off + c];
        h2 = raw_in[(size_t)(run.start_t + 1) * (size_t)in_stride + in_col_off + c];
    } else if (run.len == 1) {
        h0 = h1; h1 = h2;
        h2 = raw_in[(size_t)run.start_t * (size_t)in_stride + in_col_off + c];
    }
    hc[0 * conv_ch + c] = h0;
    hc[1 * conv_ch + c] = h1;
    hc[2 * conv_ch + c] = h2;
}

/* Generic `HG_SEQ_GDN` Gates & Recurrence (`H_v`, `H_k`, `D`, `conv_ch`, `z_dim`, `hd = z_dim / H_v` all dynamic!) */
__global__ void k_hg_gdn_gates(
    const float * __restrict__ u, const float * __restrict__ a_w, const float * __restrict__ b_w,
    const float * __restrict__ neg_exp_A, const float * __restrict__ dt_bias,
    int D, int H_v, int T, float * __restrict__ g_val, float * __restrict__ beta_val
) {
    int h = blockIdx.x, t = blockIdx.y, tid = threadIdx.x;
    if (h >= H_v || t >= T) return;
    const float *ut = u + (size_t)t * D;
    const float *aw = a_w + (size_t)h * D;
    const float *bw = b_w + (size_t)h * D;
    float da = 0.0f, db = 0.0f;
    for (int d = tid; d < D; d += 256) { float x = ut[d]; da += x * aw[d]; db += x * bw[d]; }
    __shared__ float s_a[8], s_b[8];
    int lane = tid & 31, wid = tid >> 5;
    #pragma unroll
    for (int m = 16; m > 0; m >>= 1) { da += d_shfl_xor_f32(da, m); db += d_shfl_xor_f32(db, m); }
    if (lane == 0) { s_a[wid] = da; s_b[wid] = db; }
    __syncthreads();
    if (tid == 0) {
        float sum_a = (s_a[0] + s_a[1] + s_a[2] + s_a[3]) + (s_a[4] + s_a[5] + s_a[6] + s_a[7]);
        float sum_b = (s_b[0] + s_b[1] + s_b[2] + s_b[3]) + (s_b[4] + s_b[5] + s_b[6] + s_b[7]);
        float sp = sum_a + dt_bias[h];
        sp = (sp > 20.0f) ? sp : log1pf(expf(sp));
        g_val[t * H_v + h] = neg_exp_A[h] * sp;
        beta_val[t * H_v + h] = 1.0f / (1.0f + expf(-sum_b));
    }
}

__global__ void k_hg_gdn_recurrence_slotted(
    const float * __restrict__ mixed, int conv_ch,
    const float * __restrict__ z, int z_dim,
    const float * __restrict__ g_val, const float * __restrict__ beta_val,
    const float * __restrict__ sub_norm, float * __restrict__ rec_state,
    float * __restrict__ rec_snap_t0,
    int H_v, int H_k, int gdn_gate_sigmoid, float eps,
    const hg_slot_run_t * __restrict__ runs, int n_runs,
    float * __restrict__ y_attn
) {
    int vh = blockIdx.x, ri = blockIdx.y, tid = threadIdx.x; /* 256 threads, supports hd == 128 register-resident */
    if (vh >= H_v || ri >= n_runs) return;

    hg_slot_run_t run = runs[ri];
    int hd = z_dim / H_v; /* 128 */
    int qk_tot = H_k * hd;
    int kh = vh / (H_v / H_k);
    int vd = tid >> 1;
    int hk = tid & 1;
    int kd_base = hk * 64;

    float *st_base = rec_state + ((size_t)run.slot * (size_t)H_v + (size_t)vh) * 16384u + (size_t)vd * 128u + kd_base;
    float s_reg[64];
    if (run.first_pos == 0) {
        #pragma unroll
        for (int j = 0; j < 64; j++) s_reg[j] = 0.0f;
    } else {
        #pragma unroll
        for (int j = 0; j < 64; j += 4) {
            float4 ld = *reinterpret_cast<const float4 *>(&st_base[j]);
            s_reg[j + 0] = ld.x; s_reg[j + 1] = ld.y; s_reg[j + 2] = ld.z; s_reg[j + 3] = ld.w;
        }
    }

    __shared__ float sqf[128], skf[128], sv_sh[128], sy[128];
    __shared__ float s_qk_norm[2][4];
    float inv_sqrt_hd = rsqrtf((float)hd);

    for (int step = 0; step < run.len; step++) {
        int t = run.start_t + step;
        if (tid < 128) {
            const float *mt = mixed + (size_t)t * (size_t)conv_ch;
            float qr = mt[kh * hd + tid];
            float kr = mt[qk_tot + kh * hd + tid];
            sv_sh[tid] = mt[2 * qk_tot + vh * hd + tid];
            sqf[tid] = qr; skf[tid] = kr;
            float sq = qr * qr, sk = kr * kr;
            int lane = tid & 31, wid = tid >> 5;
            #pragma unroll
            for (int m = 16; m > 0; m >>= 1) { sq += d_shfl_xor_f32(sq, m); sk += d_shfl_xor_f32(sk, m); }
            if (lane == 0) { s_qk_norm[0][wid] = sq; s_qk_norm[1][wid] = sk; }
        }
        __syncthreads();
        if (tid < 128) {
            float sq_tot = s_qk_norm[0][0] + s_qk_norm[0][1] + s_qk_norm[0][2] + s_qk_norm[0][3];
            float sk_tot = s_qk_norm[1][0] + s_qk_norm[1][1] + s_qk_norm[1][2] + s_qk_norm[1][3];
            sqf[tid] *= rsqrtf(sq_tot + eps) * inv_sqrt_hd;
            skf[tid] *= rsqrtf(sk_tot + eps);
        }
        __syncthreads();

        float dec = expf(g_val[t * H_v + vh]);
        float b_t = beta_val[t * H_v + vh];

        float rem_h = 0.0f;
        #pragma unroll
        for (int j = 0; j < 64; j++) {
            float sv = s_reg[j] * dec;
            s_reg[j] = sv;
            rem_h += sv * skf[kd_base + j];
        }
        float rem = rem_h + d_shfl_xor_f32(rem_h, 1);
        float delta = (sv_sh[vd] - rem) * b_t;

        float yv_h = 0.0f;
        #pragma unroll
        for (int j = 0; j < 64; j++) {
            float sv = s_reg[j] + delta * skf[kd_base + j];
            s_reg[j] = sv;
            yv_h += sv * sqf[kd_base + j];
        }
        if (rec_snap_t0 != NULL && step == 0 && ri == 0 && run.slot == 0) {
            float *snap_base = rec_snap_t0 + (size_t)vh * 16384u + (size_t)vd * 128u + kd_base;
            #pragma unroll
            for (int j = 0; j < 64; j += 4) {
                *reinterpret_cast<float4 *>(&snap_base[j]) = make_float4(s_reg[j + 0], s_reg[j + 1], s_reg[j + 2], s_reg[j + 3]);
            }
        }
        float yv = yv_h + d_shfl_xor_f32(yv_h, 1);
        if (hk == 0) sy[vd] = yv;
        __syncthreads();

        if (tid < 128) {
            float ss = sy[tid] * sy[tid];
            int lane = tid & 31, wid = tid >> 5;
            #pragma unroll
            for (int m = 16; m > 0; m >>= 1) ss += d_shfl_xor_f32(ss, m);
            if (lane == 0) s_qk_norm[0][wid] = ss;
        }
        __syncthreads();
        if (tid < 128) {
            float ss_tot = s_qk_norm[0][0] + s_qk_norm[0][1] + s_qk_norm[0][2] + s_qk_norm[0][3];
            float inv = rsqrtf(ss_tot * (1.0f / (float)hd) + eps);
            float z_d = z[(size_t)t * (size_t)z_dim + vh * hd + tid];
            float sig_z = 1.0f / (1.0f + expf(-z_d));
            float zg = gdn_gate_sigmoid ? sig_z : (z_d * sig_z);
            y_attn[(size_t)t * (size_t)z_dim + vh * hd + tid] = (sy[tid] * inv * sub_norm[tid]) * zg;
        }
        __syncthreads();
    }

    #pragma unroll
    for (int j = 0; j < 64; j += 4) {
        *reinterpret_cast<float4 *>(&st_base[j]) = make_float4(s_reg[j + 0], s_reg[j + 1], s_reg[j + 2], s_reg[j + 3]);
    }
}

/* ============================================================================================================
 * Multi-Stream Gated Hyper-Connections (`hc_count > 1`), Host-Mmap `PLE` Injection & 1M-Context `QSA` Kernels
 * ============================================================================================================ */

__global__ void k_hg_expand_hc(const float * __restrict__ src, float * __restrict__ dst, int T, int D, int hc_count) {
    int idx = blockIdx.x * 256 + threadIdx.x;
    int hd_tot = hc_count * D;
    if (idx >= T * hd_tot) return;
    int t = idx / hd_tot;
    int d = idx % D;
    dst[idx] = src[(size_t)t * D + d];
}

__global__ void k_hg_group_rmsnorm(
    const float * __restrict__ x, const float * __restrict__ w, float * __restrict__ y,
    int T, int hc_count, int D, float eps
) {
    int s = blockIdx.x, t = blockIdx.y, tid = threadIdx.x;
    if (s >= hc_count || t >= T) return;
    size_t base = ((size_t)t * hc_count + s) * (size_t)D;
    const float *xs = x + base;
    const float *ws = w + (size_t)s * D;
    float *ys = y + base;
    __shared__ float s_wsum[8];
    float ss = 0.0f;
    for (int d = tid; d < D; d += 256) { float v = xs[d]; ss += v * v; }
    float inv = rsqrtf(d_block_sum256(ss, tid, s_wsum) * (1.0f / (float)D) + eps);
    for (int d = tid; d < D; d += 256) ys[d] = xs[d] * inv * ws[d];
}

__global__ void k_hg_silu_scale_inplace(float * __restrict__ v, int n, float scale) {
    int idx = blockIdx.x * 256 + threadIdx.x;
    if (idx >= n) return;
    float x = v[idx] * scale;
    v[idx] = x / (1.0f + expf(-x));
}

__global__ void k_hg_hc_mix_out(
    const float * __restrict__ hc_normed, const float * __restrict__ up_out,
    float * __restrict__ mixed_u, int T, int hc_count, int D
) {
    int idx = blockIdx.x * 256 + threadIdx.x;
    if (idx >= T * D) return;
    int t = idx / D, d = idx % D;
    size_t base = (size_t)t * hc_count * D + d;
    float acc = 0.0f;
    for (int s = 0; s < hc_count; s++) {
        float u = up_out[base + (size_t)s * D];
        float w = 1.0f / (1.0f + expf(-u));
        acc += w * hc_normed[base + (size_t)s * D];
    }
    mixed_u[idx] = acc * (1.0f / (float)hc_count);
}

__global__ void k_hg_hc_inj_weights(
    const float * __restrict__ hc_normed, const float * __restrict__ inj_w_mat,
    float * __restrict__ out_inj_w, int T, int hc_count, int D
) {
    int s = blockIdx.x, t = blockIdx.y, tid = threadIdx.x;
    int hd_tot = hc_count * D;
    if (s >= hc_count || t >= T) return;
    const float *xt = hc_normed + (size_t)t * hd_tot;
    const float *wr = inj_w_mat + (size_t)s * hd_tot;
    __shared__ float s_wsum[8];
    float dot = 0.0f;
    for (int i = tid; i < hd_tot; i += 256) dot += xt[i] * wr[i];
    float sum = d_block_sum256(dot, tid, s_wsum) * (1.0f / (float)hc_count);
    if (tid == 0) out_inj_w[t * hc_count + s] = 2.0f / (1.0f + expf(-sum));
}

__global__ void k_hg_hc_inject_add(
    float * __restrict__ d_x_hc, const float * __restrict__ branch_o, const float * __restrict__ inj_w,
    int T, int hc_count, int D
) {
    int idx = blockIdx.x * 256 + threadIdx.x;
    int hd_tot = hc_count * D;
    if (idx >= T * hd_tot) return;
    int t = idx / hd_tot;
    int rem = idx % hd_tot;
    int s = rem / D, d = rem % D;
    d_x_hc[idx] += branch_o[(size_t)t * D + d] * inj_w[t * hc_count + s];
}

__global__ void k_hg_hc_broadcast_add(
    float * __restrict__ d_x_hc, const float * __restrict__ branch_o, int T, int hc_count, int D
) {
    int idx = blockIdx.x * 256 + threadIdx.x;
    int hd_tot = hc_count * D;
    if (idx >= T * hd_tot) return;
    int t = idx / hd_tot;
    int d = idx % D;
    d_x_hc[idx] += branch_o[(size_t)t * D + d];
}

/* ============================================================================================================
 * 2-Stage CUDA-Graph-Invariant On-GPU Top-64 + Top-P + Temperature Sampler (`k_sample_top4_stage1` / `stage2`)
 *   - Stage 1 (`256` blocks x `256` threads): strided `idx % 256 == b` scan dispersing adjacent BPE tokens
 *     across all 256 blocks -> `1,024` `(val, idx)` candidates.
 *   - Stage 2 (`1` block x `256` threads per output row):
 *       * `temperature <= 1e-5f` or `top_p <= 0.0f`: exact deterministic argmax (100% identical to greedy!).
 *       * `temperature > 1e-5f`: extracts sorted Top-64, divides by `temperature`, computes numerically stable
 *         softmax (`expf(v - max_v)`), applies `top_p` nucleus cutoff (renormalizing over Top-64 on ultra-high
 *         entropy), draws `u` via SplitMix64 from `rng_seed + u_row`, and writes chosen token to `d_argmax[u]`.
 * ============================================================================================================ */

static __device__ __forceinline__ int d_shfl_xor_i32(int v, int m) {
#ifdef __HIP_PLATFORM_AMD__
    return __shfl_xor(v, m, 32);
#else
    return __shfl_xor_sync(0xffffffffu, v, m);
#endif
}

__global__ void k_sample_top4_stage1(
    const float * __restrict__ logits, int V, const hg_sample_params_t * __restrict__ params,
    float * __restrict__ cand_v, int * __restrict__ cand_i
) {
    int b   = blockIdx.x;   /* 0..255 */
    int u   = blockIdx.y;   /* 0..n_out-1 */
    int tid = threadIdx.x;  /* 0..255 */
    int wid = tid >> 5, lane = tid & 31;
    const float *lg = logits + (size_t)u * (size_t)V;
    bool greedy = (!params || params->temperature <= 1e-5f || params->top_p <= 0.0f);

    __shared__ float s_wv[8];
    __shared__ int   s_wi[8];
    __shared__ int   s_win_i;

    int n_segs = (V + 255) >> 8;
    if (greedy) {
        float bv = -1e38f;
        int   bi = V;
        for (int seg = tid; seg < n_segs; seg += 256) {
            int idx = (seg << 8) + b;
            if (idx < V) {
                float v = lg[idx];
                if (v > bv || (v == bv && idx < bi)) { bv = v; bi = idx; }
            }
        }
        #pragma unroll
        for (int m = 16; m > 0; m >>= 1) {
            float ov = d_shfl_xor_f32(bv, m);
            int   oi = d_shfl_xor_i32(bi, m);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { s_wv[wid] = bv; s_wi[wid] = bi; }
        __syncthreads();
        if (tid == 0) {
            float wv = s_wv[0];
            int   wi = s_wi[0];
            for (int w = 1; w < 8; w++) {
                if (s_wv[w] > wv || (s_wv[w] == wv && s_wi[w] < wi)) { wv = s_wv[w]; wi = s_wi[w]; }
            }
            int base = (u * 256 + b) * 4;
            cand_v[base + 0] = wv;      cand_i[base + 0] = (wi < V) ? wi : 0;
            cand_v[base + 1] = -1e38f;  cand_i[base + 1] = 0;
            cand_v[base + 2] = -1e38f;  cand_i[base + 2] = 0;
            cand_v[base + 3] = -1e38f;  cand_i[base + 3] = 0;
        }
        return;
    }

    float tv[4] = {-1e38f, -1e38f, -1e38f, -1e38f};
    int   ti[4] = {V, V, V, V};
    for (int seg = tid; seg < n_segs; seg += 256) {
        int idx = (seg << 8) + b;
        if (idx < V) {
            float v = lg[idx];
            if (v > tv[3] || (v == tv[3] && idx < ti[3])) {
                tv[3] = v; ti[3] = idx;
                #pragma unroll
                for (int p = 3; p > 0; p--) {
                    if (tv[p] > tv[p - 1] || (tv[p] == tv[p - 1] && ti[p] < ti[p - 1])) {
                        float sv = tv[p - 1]; tv[p - 1] = tv[p]; tv[p] = sv;
                        int   si = ti[p - 1]; ti[p - 1] = ti[p]; ti[p] = si;
                    }
                }
            }
        }
    }

    int cur = 0;
    #pragma unroll
    for (int k = 0; k < 4; k++) {
        float bv = (cur < 4) ? tv[cur] : -1e38f;
        int   bi = (cur < 4) ? ti[cur] : V;
        #pragma unroll
        for (int m = 16; m > 0; m >>= 1) {
            float ov = d_shfl_xor_f32(bv, m);
            int   oi = d_shfl_xor_i32(bi, m);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { s_wv[wid] = bv; s_wi[wid] = bi; }
        __syncthreads();
        if (tid == 0) {
            float wv = s_wv[0];
            int   wi = s_wi[0];
            for (int w = 1; w < 8; w++) {
                if (s_wv[w] > wv || (s_wv[w] == wv && s_wi[w] < wi)) { wv = s_wv[w]; wi = s_wi[w]; }
            }
            s_win_i = wi;
            int base = (u * 256 + b) * 4;
            cand_v[base + k] = wv;
            cand_i[base + k] = (wi < V) ? wi : 0;
        }
        __syncthreads();
        if (cur < 4 && ti[cur] == s_win_i && s_win_i < V) cur++;
    }
}

__global__ void k_sample_top64_stage2(
    const float * __restrict__ cand_v, const int * __restrict__ cand_i, int V,
    const hg_sample_params_t * __restrict__ params, int * __restrict__ out_idx
) {
    int u   = blockIdx.x;
    int tid = threadIdx.x;
    int wid = tid >> 5, lane = tid & 31;

    hg_sample_params_t sp;
    if (params) {
        sp = *params;
    } else {
        sp.temperature = 0.0f; sp.top_p = 1.0f; sp.rng_seed = 0ULL;
    }

    __shared__ float s_wv[8];
    __shared__ int   s_wi[8];
    __shared__ int   s_ws[8];

    if (sp.temperature <= 1e-5f || sp.top_p <= 0.0f) {
        float bv = cand_v[(u * 256 + tid) * 4];
        int   bi = cand_i[(u * 256 + tid) * 4];
        #pragma unroll
        for (int m = 16; m > 0; m >>= 1) {
            float ov = d_shfl_xor_f32(bv, m);
            int   oi = d_shfl_xor_i32(bi, m);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { s_wv[wid] = bv; s_wi[wid] = bi; }
        __syncthreads();
        if (tid == 0) {
            float wv = s_wv[0];
            int   wi = s_wi[0];
            for (int w = 1; w < 8; w++) {
                if (s_wv[w] > wv || (s_wv[w] == wv && s_wi[w] < wi)) { wv = s_wv[w]; wi = s_wi[w]; }
            }
            out_idx[u] = wi;
        }
        return;
    }

    __shared__ float s_cv[1024];
    __shared__ int   s_ci[1024];
    __shared__ float s_top_v[64];
    __shared__ int   s_top_i[64];

    const float *cv_row = cand_v + (size_t)u * 1024u;
    const int   *ci_row = cand_i + (size_t)u * 1024u;
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        int idx = tid * 4 + j;
        s_cv[idx] = cv_row[idx];
        s_ci[idx] = ci_row[idx];
    }
    __syncthreads();

    for (int k = 0; k < 64; k++) {
        float bv = -1e38f;
        int   bi = V;
        int   bs = -1;
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            int slot = tid * 4 + j;
            float v  = s_cv[slot];
            int   ci = s_ci[slot];
            if (v > -1e37f && (v > bv || (v == bv && ci < bi))) {
                bv = v; bi = ci; bs = slot;
            }
        }
        #pragma unroll
        for (int m = 16; m > 0; m >>= 1) {
            float ov = d_shfl_xor_f32(bv, m);
            int   oi = d_shfl_xor_i32(bi, m);
            int   os = d_shfl_xor_i32(bs, m);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; bs = os; }
        }
        if (lane == 0) { s_wv[wid] = bv; s_wi[wid] = bi; s_ws[wid] = bs; }
        __syncthreads();
        if (tid == 0) {
            float wv = s_wv[0];
            int   wi = s_wi[0];
            int   ws = s_ws[0];
            for (int w = 1; w < 8; w++) {
                if (s_wv[w] > wv || (s_wv[w] == wv && s_wi[w] < wi)) {
                    wv = s_wv[w]; wi = s_wi[w]; ws = s_ws[w];
                }
            }
            s_top_v[k] = wv;
            s_top_i[k] = wi;
            if (ws >= 0) s_cv[ws] = -1e38f;
        }
        __syncthreads();
    }

    if (tid == 0) {
        int n_valid = 0;
        while (n_valid < 64 && s_top_v[n_valid] > -1e37f && s_top_i[n_valid] < V) n_valid++;
        if (n_valid <= 0) {
            out_idx[u] = 0;
            return;
        }
        float inv_t = 1.0f / fmaxf(sp.temperature, 1e-5f);
        float max_v = s_top_v[0];
        float probs[64];
        float sum_p = 0.0f;
        for (int k = 0; k < n_valid; k++) {
            float p = expf((s_top_v[k] - max_v) * inv_t);
            probs[k] = p;
            sum_p += p;
        }
        float inv_sum = 1.0f / fmaxf(sum_p, 1e-20f);
        float cum = 0.0f;
        int cutoff = n_valid;
        for (int k = 0; k < n_valid; k++) {
            probs[k] *= inv_sum;
            cum += probs[k];
            if (sp.top_p < 1.0f && cum >= sp.top_p) {
                cutoff = k + 1;
                break;
            }
        }
        uint64_t z = (sp.rng_seed + (uint64_t)u) + 0x9E3779B97F4A7C15ULL;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        z = z ^ (z >> 31);
        float u_rand = (float)((z >> 40) & 0xFFFFFFULL) * (1.0f / 16777216.0f);
        float thresh = u_rand * cum;
        float acc = 0.0f;
        int chosen = s_top_i[cutoff - 1];
        for (int k = 0; k < cutoff; k++) {
            acc += probs[k];
            if (thresh <= acc) {
                chosen = s_top_i[k];
                break;
            }
        }
        out_idx[u] = chosen;
    }
}

static inline void emit_hg_sample_or_argmax(
    hg_engine_gpu_ctx_t *C, int n_out, const hg_sample_params_t *d_params, cudaStream_t st
) {
    if (C->d_sample_cand_v && C->d_sample_cand_i) {
        k_sample_top4_stage1<<<dim3(256u, (unsigned int)n_out), 256, 0, st>>>(
            C->d_logits, (int)C->vocab_size, d_params, C->d_sample_cand_v, C->d_sample_cand_i
        );
        k_sample_top64_stage2<<<(unsigned int)n_out, 256, 0, st>>>(
            C->d_sample_cand_v, C->d_sample_cand_i, (int)C->vocab_size, d_params, C->d_argmax
        );
    } else {
        k_argmax_f32_batched<<<n_out, 256, 0, st>>>(C->d_logits, (int)C->vocab_size, C->d_argmax);
    }
}

__global__ void k_hg_gather_rows_strided(
    const float * __restrict__ src, const int * __restrict__ rows, float * __restrict__ dst,
    int n_out, int row_elems
) {
    int idx = blockIdx.x * 256 + threadIdx.x;
    if (idx >= n_out * row_elems) return;
    int o = idx / row_elems, c = idx % row_elems;
    dst[idx] = src[(size_t)rows[o] * row_elems + c];
}

__global__ void k_hg_ple_gate_value(
    const float * __restrict__ k_normed, const float * __restrict__ q_normed, const float * __restrict__ val,
    const int * __restrict__ d_ids,
    int T, int hc_count, int D, float * __restrict__ out_gated_val
) {
    int s = blockIdx.x, t = blockIdx.y, tid = threadIdx.x;
    if (s >= hc_count || t >= T) return;
    size_t base = ((size_t)t * hc_count + s) * (size_t)D;
    float *gv = out_gated_val + base;
    if (d_ids != NULL && d_ids[t] < 0) {
        for (int d = tid; d < D; d += 256) gv[d] = 0.0f;
        return;
    }
    const float *ks = k_normed + base;
    const float *qs = q_normed + base;
    const float *vt = val + (size_t)t * D;
    __shared__ float s_wsum[8];
    float dot = 0.0f;
    for (int d = tid; d < D; d += 256) dot += ks[d] * qs[d];
    float g_raw = d_block_sum256(dot, tid, s_wsum) * rsqrtf((float)D);
    float g_abs = fmaxf(fabsf(g_raw), 1e-6f);
    float g_sgn = (g_raw > 0.0f) ? 1.0f : ((g_raw < 0.0f) ? -1.0f : 0.0f);
    float gate  = sqrtf(g_abs) * g_sgn;
    float sig   = 1.0f / (1.0f + expf(-gate));
    for (int d = tid; d < D; d += 256) gv[d] = sig * vt[d];
}

__global__ void k_hg_ple_zero_soft_rows(
    float * __restrict__ gv_normed, const int * __restrict__ d_ids, int T, int ch_tot
) {
    int c = blockIdx.x * 256 + threadIdx.x;
    int t = blockIdx.y;
    if (c >= ch_tot || t >= T) return;
    if (d_ids != NULL && d_ids[t] < 0) {
        gv_normed[(size_t)t * ch_tot + c] = 0.0f;
    }
}

__global__ void k_hg_ple_dilated_conv_add(
    const float * __restrict__ gv_normed, const float * __restrict__ gated_val,
    const float * __restrict__ conv_w, const float * __restrict__ conv_hist,
    const int * __restrict__ d_ids,
    const int * __restrict__ d_slots, const int * __restrict__ d_pos,
    int T, int ch_tot, int dilation, float * __restrict__ d_x_hc
) {
    int c = blockIdx.x * 256 + threadIdx.x;
    int t = blockIdx.y;
    if (c >= ch_tot || t >= T) return;
    if (d_ids != NULL && d_ids[t] < 0) return;
    int slot = d_slots[t], pos_i = d_pos[t];
    int hist_len = 3 * dilation; /* 9 */
    const float *cw = conv_w + (size_t)c * 4;
    float acc = 0.0f;
    #pragma unroll
    for (int tap = 0; tap < 4; tap++) {
        int lag = (3 - tap) * dilation; /* 9, 6, 3, 0 */
        float v = 0.0f;
        if (pos_i >= lag) {
            if (t >= lag && d_slots[t - lag] == slot && d_pos[t - lag] == pos_i - lag) {
                v = gv_normed[(size_t)(t - lag) * ch_tot + c];
            } else if (lag > 0) {
                int step = 0;
                while (step < t && d_slots[t - 1 - step] == slot && d_pos[t - 1 - step] == pos_i - 1 - step) step++;
                int back = lag - step;
                if (back >= 1 && back <= hist_len) {
                    v = conv_hist[((size_t)slot * hist_len + (hist_len - back)) * ch_tot + c];
                }
            }
        }
        acc += v * cw[tap];
    }
    float conv_y = acc / (1.0f + expf(-acc));
    size_t idx = (size_t)t * ch_tot + c;
    d_x_hc[idx] += gated_val[idx] + conv_y;
}

__global__ void k_hg_ple_update_hist(
    const float * __restrict__ gv_normed, float * __restrict__ conv_hist,
    const hg_slot_run_t * __restrict__ runs, int n_runs, int ch_tot, int dilation
) {
    int c = blockIdx.x * 256 + threadIdx.x;
    int ri = blockIdx.y;
    if (c >= ch_tot || ri >= n_runs) return;
    hg_slot_run_t run = runs[ri];
    int hist_len = 3 * dilation; /* 9 */
    float tmp[16]; /* supports dilation <= 5 (hist_len <= 15) */
    float *hbase = conv_hist + (size_t)run.slot * hist_len * ch_tot + c;
    if (run.first_pos == 0) {
        for (int i = 0; i < hist_len; i++) tmp[i] = 0.0f;
    } else {
        for (int i = 0; i < hist_len; i++) tmp[i] = hbase[(size_t)i * ch_tot];
    }
    int keep = (run.len >= hist_len) ? 0 : (hist_len - run.len);
    for (int i = 0; i < keep; i++) tmp[i] = tmp[i + run.len];
    int copy_n = hist_len - keep;
    int src_start = run.start_t + run.len - copy_n;
    for (int i = 0; i < copy_n; i++) {
        tmp[keep + i] = gv_normed[(size_t)(src_start + i) * ch_tot + c];
    }
    for (int i = 0; i < hist_len; i++) hbase[(size_t)i * ch_tot] = tmp[i];
}

__device__ __forceinline__ float d_block_sum128(float v, int tid, float *s_wsum) {
    int lane = tid & 31, wid = tid >> 5;
    #pragma unroll
    for (int m = 16; m > 0; m >>= 1) v += d_shfl_xor_f32(v, m);
    if (lane == 0) s_wsum[wid] = v;
    __syncthreads();
    return s_wsum[0] + s_wsum[1] + s_wsum[2] + s_wsum[3];
}

__device__ __forceinline__ int d_mrope_freq_pos(
    int freq_idx, int half, int slot_i, int pos_i,
    const int * __restrict__ d_mrope_pos3, int t,
    const int * __restrict__ d_slot_rope_delta
) {
    if (d_mrope_pos3 != NULL) {
        int pt = d_mrope_pos3[3 * t + 0];
        int ph = d_mrope_pos3[3 * t + 1];
        int pw = d_mrope_pos3[3 * t + 2];
        if (half == 32) {
            if ((freq_idx % 3) == 1 && freq_idx < 33) return ph;
            if ((freq_idx % 3) == 2 && freq_idx < 30) return pw;
        }
        return pt;
    }
    return pos_i + (d_slot_rope_delta != NULL ? d_slot_rope_delta[slot_i] : 0);
}

__global__ void k_hg_qsa_prep_q(
    float * __restrict__ qsa_qk, const float * __restrict__ qsa_qn, const float * __restrict__ inv_freq,
    const int * __restrict__ d_slots, const int * __restrict__ d_pos,
    const int * __restrict__ d_mrope_pos3, const int * __restrict__ d_slot_rope_delta,
    int T, int n_q_heads, int hd, int rot_dim, float eps
) {
    int h = blockIdx.x, t = blockIdx.y, tid = threadIdx.x; /* 128 threads */
    if (h >= n_q_heads || t >= T || tid >= hd) return;
    int stride = (n_q_heads + 1) * hd;
    float *qh = qsa_qk + (size_t)t * stride + h * hd;
    __shared__ float s_wsum[4];
    float v = qh[tid];
    float inv = rsqrtf(d_block_sum128(v * v, tid, s_wsum) * (1.0f / (float)hd) + eps);
    v = v * inv * qsa_qn[tid];
    qh[tid] = v;
    __syncthreads();
    int half = rot_dim >> 1;
    if (tid < half && inv_freq) {
        int r_pos = d_mrope_freq_pos(tid, half, d_slots[t], d_pos[t], d_mrope_pos3, t, d_slot_rope_delta);
        float ang = (float)r_pos * inv_freq[tid];
        float cs = cosf(ang), sn = sinf(ang);
        float f1 = qh[tid], f2 = qh[half + tid];
        qh[tid]        = f1 * cs - f2 * sn;
        qh[half + tid] = f2 * cs + f1 * sn;
    }
}

__global__ void k_hg_qsa_compress_k_runs(
    const float * __restrict__ qsa_qk, const float * __restrict__ qsa_kn, const float * __restrict__ inv_freq,
    float * __restrict__ qsa_tail, float * __restrict__ tail_snap_t0, uint16_t * __restrict__ qsa_k_comp,
    const hg_slot_run_t * __restrict__ runs, int n_runs,
    int n_q_heads, int hd, int rot_dim, int comp_ratio, int max_groups, float eps
) {
    int ri = blockIdx.x, tid = threadIdx.x; /* 128 threads */
    if (ri >= n_runs || tid >= hd) return;
    hg_slot_run_t run = runs[ri];
    int stride = (n_q_heads + 1) * hd;
    int k_off  = n_q_heads * hd;
    float *slot_tail = qsa_tail + (size_t)run.slot * comp_ratio * hd;
    uint16_t *slot_kc = qsa_k_comp + (size_t)run.slot * max_groups * hd;
    __shared__ float sm_k[128], s_wsum[4];

    for (int step = 0; step < run.len; step++) {
        int t = run.start_t + step;
        int pos_i = run.first_pos + step;
        int rem = pos_i % comp_ratio;
        float kv = qsa_qk[(size_t)t * stride + k_off + tid];
        slot_tail[rem * hd + tid] = kv;
        __syncthreads();
        if (tail_snap_t0 != NULL && step == 0 && ri == 0 && run.slot == 0) {
            for (int j = 0; j < comp_ratio; j++) {
                tail_snap_t0[j * hd + tid] = slot_tail[j * hd + tid];
            }
        }
        if (rem == comp_ratio - 1) {
            int g = pos_i / comp_ratio;
            if (g < max_groups) {
                float m = 0.0f;
                for (int j = 0; j < comp_ratio; j++) m += slot_tail[j * hd + tid];
                m *= (1.0f / (float)comp_ratio);
                float inv = rsqrtf(d_block_sum128(m * m, tid, s_wsum) * (1.0f / (float)hd) + eps);
                sm_k[tid] = m * inv * qsa_kn[tid];
                __syncthreads();
                int half = rot_dim >> 1;
                if (tid < half && inv_freq) {
                    float ang = (float)(g * comp_ratio) * inv_freq[tid];
                    float cs = cosf(ang), sn = sinf(ang);
                    float f1 = sm_k[tid], f2 = sm_k[half + tid];
                    sm_k[tid]        = f1 * cs - f2 * sn;
                    sm_k[half + tid] = f2 * cs + f1 * sn;
                }
                __syncthreads();
                slot_kc[(size_t)g * hd + tid] = d_f32_to_bf16_rne(sm_k[tid]);
            }
        }
        __syncthreads();
    }
}

/* O(N/256) Binary-Search Top-Budget Group Selector + Sparse Causal GQA for 2K..1M Context! */
__global__ void k_hg_qsa_select_indices(
    const float * __restrict__ qsa_qk, const uint16_t * __restrict__ qsa_k_comp,
    const int * __restrict__ d_slots, const int * __restrict__ d_pos,
    int T, int n_q_heads, int hd, int budget, int comp_ratio, int max_groups,
    int * __restrict__ out_sel_idx /* [T, budget + comp_ratio + 4], element 0 = count */
) {
    int t = blockIdx.x, tid = threadIdx.x; /* 256 threads */
    if (t >= T) return;
    int slot = d_slots[t], pos_i = d_pos[t];
    int seq_len = pos_i + 1;
    int out_stride = budget + comp_ratio + 4;
    int *dst = out_sel_idx + (size_t)t * out_stride;

    int complete_groups = seq_len / comp_ratio;
    int group_budget = budget / comp_ratio;

    if (complete_groups <= group_budget) {
        /* Exact dense causal selection */
        if (tid == 0) dst[0] = seq_len;
        for (int j = tid; j < seq_len; j += 256) dst[1 + j] = j;
        return;
    }

    int qk_stride = (n_q_heads + 1) * hd;
    const float *qt = qsa_qk + (size_t)t * qk_stride;
    const uint16_t *slot_kc = qsa_k_comp + (size_t)slot * max_groups * hd;
    __shared__ float sq[4][128];
    for (int i = tid; i < n_q_heads * hd && i < 512; i += 256) {
        sq[i / hd][i % hd] = qt[i];
    }
    __syncthreads();

    float inv_sqrt_hd = rsqrtf((float)hd);
    float local_min = 1e30f, local_max = -1e30f;
    for (int g = tid; g < complete_groups; g += 256) {
        const uint16_t *kg = slot_kc + (size_t)g * hd;
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        for (int d = 0; d < hd; d++) {
            float kv = d_bf16_to_f32_u16(__ldg(&kg[d]));
            d0 += sq[0][d] * kv;
            if (n_q_heads > 1) d1 += sq[1][d] * kv;
            if (n_q_heads > 2) d2 += sq[2][d] * kv;
            if (n_q_heads > 3) d3 += sq[3][d] * kv;
        }
        float sc = (fmaxf(0.0f, d0) + fmaxf(0.0f, d1) + fmaxf(0.0f, d2) + fmaxf(0.0f, d3)) * inv_sqrt_hd;
        if (sc < local_min) local_min = sc;
        if (sc > local_max) local_max = sc;
    }

    __shared__ float s_red[8], s_lo, s_hi;
    __shared__ int s_cnt;
    int lane = tid & 31, wid = tid >> 5;
    float wmin = local_min, wmax = local_max;
    for (int m = 16; m > 0; m >>= 1) {
        wmin = fminf(wmin, d_shfl_xor_f32(wmin, m));
        wmax = fmaxf(wmax, d_shfl_xor_f32(wmax, m));
    }
    if (lane == 0) s_red[wid] = wmin;
    __syncthreads();
    if (tid == 0) {
        float mn = s_red[0];
        for (int w = 1; w < 8; w++) mn = fminf(mn, s_red[w]);
        s_lo = mn - 1e-6f;
    }
    __syncthreads();
    if (lane == 0) s_red[wid] = wmax;
    __syncthreads();
    if (tid == 0) {
        float mx = s_red[0];
        for (int w = 1; w < 8; w++) mx = fmaxf(mx, s_red[w]);
        s_hi = mx + 1e-6f;
    }
    __syncthreads();

    for (int it = 0; it < 22; it++) {
        float mid = 0.5f * (s_lo + s_hi);
        int c_loc = 0;
        for (int g = tid; g < complete_groups; g += 256) {
            const uint16_t *kg = slot_kc + (size_t)g * hd;
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            for (int d = 0; d < hd; d++) {
                float kv = d_bf16_to_f32_u16(__ldg(&kg[d]));
                d0 += sq[0][d] * kv;
                if (n_q_heads > 1) d1 += sq[1][d] * kv;
                if (n_q_heads > 2) d2 += sq[2][d] * kv;
                if (n_q_heads > 3) d3 += sq[3][d] * kv;
            }
            float sc = (fmaxf(0.0f, d0) + fmaxf(0.0f, d1) + fmaxf(0.0f, d2) + fmaxf(0.0f, d3)) * inv_sqrt_hd;
            if (sc > mid) c_loc++;
        }
        float tot_c = d_block_sum256((float)c_loc, tid, s_red);
        if (tid == 0) {
            if ((int)tot_c > group_budget) s_lo = mid;
            else s_hi = mid;
        }
        __syncthreads();
    }

    if (tid == 0) s_cnt = 0;
    __syncthreads();

    float thresh_strict = s_hi;
    float thresh_tie    = s_lo;
    /* Pass 1: strictly > thresh_strict */
    for (int g = tid; g < complete_groups; g += 256) {
        const uint16_t *kg = slot_kc + (size_t)g * hd;
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        for (int d = 0; d < hd; d++) {
            float kv = d_bf16_to_f32_u16(__ldg(&kg[d]));
            d0 += sq[0][d] * kv;
            if (n_q_heads > 1) d1 += sq[1][d] * kv;
            if (n_q_heads > 2) d2 += sq[2][d] * kv;
            if (n_q_heads > 3) d3 += sq[3][d] * kv;
        }
        float sc = (fmaxf(0.0f, d0) + fmaxf(0.0f, d1) + fmaxf(0.0f, d2) + fmaxf(0.0f, d3)) * inv_sqrt_hd;
        if (sc > thresh_strict) {
            int idx_g = atomicAdd(&s_cnt, 1);
            if (idx_g < group_budget) {
                for (int j = 0; j < comp_ratio; j++) dst[1 + idx_g * comp_ratio + j] = g * comp_ratio + j;
            }
        }
    }
    __syncthreads();

    /* Pass 2: fill ties in [thresh_tie, thresh_strict] up to group_budget */
    if (s_cnt < group_budget) {
        for (int g = tid; g < complete_groups; g += 256) {
            if (s_cnt >= group_budget) break;
            const uint16_t *kg = slot_kc + (size_t)g * hd;
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            for (int d = 0; d < hd; d++) {
                float kv = d_bf16_to_f32_u16(__ldg(&kg[d]));
                d0 += sq[0][d] * kv;
                if (n_q_heads > 1) d1 += sq[1][d] * kv;
                if (n_q_heads > 2) d2 += sq[2][d] * kv;
                if (n_q_heads > 3) d3 += sq[3][d] * kv;
            }
            float sc = (fmaxf(0.0f, d0) + fmaxf(0.0f, d1) + fmaxf(0.0f, d2) + fmaxf(0.0f, d3)) * inv_sqrt_hd;
            if (sc <= thresh_strict && sc >= thresh_tie) {
                int idx_g = atomicAdd(&s_cnt, 1);
                if (idx_g < group_budget) {
                    for (int j = 0; j < comp_ratio; j++) dst[1 + idx_g * comp_ratio + j] = g * comp_ratio + j;
                }
            }
        }
    }
    __syncthreads();

    if (tid == 0) {
        int sel_groups = s_cnt < group_budget ? s_cnt : group_budget;
        int n_tok = sel_groups * comp_ratio;
        for (int tp = complete_groups * comp_ratio; tp < seq_len; tp++) {
            dst[1 + n_tok++] = tp;
        }
        dst[0] = n_tok;
    }
}

__global__ void k_hg_qsa_sparse_attn_slotted(
    const float * __restrict__ q_buf,
    const uint16_t * __restrict__ k_cache, const uint16_t * __restrict__ v_cache,
    const int * __restrict__ sel_idx, int sel_stride,
    float * __restrict__ y_attn,
    const int * __restrict__ d_slots, int slot_stride,
    int Hq, int Hkv, int hd, int has_gate, float sc, int bf16_round
) {
    int h = blockIdx.x, t = blockIdx.y; /* 128 threads = 4 warps */
    int warp_id = threadIdx.x >> 5;
    int lane    = threadIdx.x & 31;
    int slot_i  = d_slots[t];
    const int *sel = sel_idx + (size_t)t * sel_stride;
    int n_sel   = sel[0];
    int kv_h    = h / (Hq / Hkv);
    int kv_dim  = Hkv * hd;
    int q_hstride = has_gate ? (2 * hd) : hd;

    size_t slot_base = (size_t)slot_i * (size_t)slot_stride * (size_t)kv_dim;
    const uint16_t *slot_k = k_cache + slot_base;
    const uint16_t *slot_v = v_cache + slot_base;
    const float *qh = q_buf + ((size_t)t * (size_t)Hq + h) * (size_t)q_hstride;
    const float *gh = qh + hd;

    float q_reg[8] = {0.f};
    float o_reg[8] = {0.f};
    for (int c = 0; c * 32 + lane < hd && c < 8; c++) q_reg[c] = qh[c * 32 + lane];

    float m_i = -1e30f, l_i = 0.0f;
    for (int idx = warp_id; idx < n_sel; idx += 4) {
        int pos = sel[1 + idx];
        const uint16_t *kh = slot_k + (size_t)pos * (size_t)kv_dim + kv_h * hd;
        float dot = 0.0f;
        for (int c = 0; c * 32 + lane < hd && c < 8; c++) {
            dot += q_reg[c] * d_bf16_to_f32_u16(__ldg(&kh[c * 32 + lane]));
        }
        #ifdef __HIP_PLATFORM_AMD__
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_down(dot, off, 32);
        dot = __shfl(dot, 0, 32);
        #else
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_down_sync(0xffffffffu, dot, off);
        dot = __shfl_sync(0xffffffffu, dot, 0);
        #endif
        float s = dot * sc;
        float m_new = fmaxf(m_i, s);
        float alpha = expf(m_i - m_new);
        float beta  = expf(s - m_new);
        l_i = l_i * alpha + beta;
        const uint16_t *vh = slot_v + (size_t)pos * (size_t)kv_dim + kv_h * hd;
        for (int c = 0; c * 32 + lane < hd && c < 8; c++) {
            o_reg[c] = o_reg[c] * alpha + beta * d_bf16_to_f32_u16(__ldg(&vh[c * 32 + lane]));
        }
        m_i = m_new;
    }

    __shared__ float sm_m[4], sm_l[4], sm_o[4][256];
    if (lane == 0) { sm_m[warp_id] = m_i; sm_l[warp_id] = l_i; }
    for (int c = 0; c * 32 + lane < hd && c < 8; c++) sm_o[warp_id][c * 32 + lane] = o_reg[c];
    __syncthreads();

    if (warp_id == 0) {
        float m_max = fmaxf(fmaxf(sm_m[0], sm_m[1]), fmaxf(sm_m[2], sm_m[3]));
        float w_sc[4], l_sum = 0.0f;
        for (int w = 0; w < 4; w++) {
            w_sc[w] = (sm_l[w] > 0.0f) ? expf(sm_m[w] - m_max) : 0.0f;
            l_sum += sm_l[w] * w_sc[w];
        }
        float inv_l = 1.0f / (l_sum + 1e-12f);
        float *yh = y_attn + ((size_t)t * (size_t)Hq + h) * (size_t)hd;
        for (int c = 0; c * 32 + lane < hd && c < 8; c++) {
            int d = c * 32 + lane;
            float acc = (sm_o[0][d] * w_sc[0] + sm_o[1][d] * w_sc[1] + sm_o[2][d] * w_sc[2] + sm_o[3][d] * w_sc[3]) * inv_l;
            if (has_gate) acc *= (1.0f / (1.0f + expf(-gh[d])));
            yh[d] = bf16_round ? d_bf16_round(acc) : acc;
        }
    }
}

/* Generic `HG_SEQ_MAMBA2` Register-Resident Multi-Head SSM Scan + Grouped Gated RMSNorm! */
__global__ void k_hg_mamba2_ssm_slotted(
    const float * __restrict__ conv_act, int conv_ch,
    const float * __restrict__ dt_out, const float * __restrict__ dt_bias,
    const float * __restrict__ A_vec, const float * __restrict__ D_skip,
    float * __restrict__ ssm_state,
    int H_ssm, int hd, int d_state, int n_groups, int inner_dim, int bf16_round,
    const hg_slot_run_t * __restrict__ runs, int n_runs,
    float * __restrict__ y_ssm
) {
    int h = blockIdx.x, ri = blockIdx.y, tid = threadIdx.x; /* 256 threads: 64 d-lanes x 4 state-quarters (32 regs) */
    if (h >= H_ssm || ri >= n_runs) return;

    hg_slot_run_t run = runs[ri];
    int grp = h / (H_ssm / n_groups);
    float A_h = A_vec[h], D_h = D_skip[h], dt_b = dt_bias[h];
    int d_lane = tid >> 2;  /* 0..63 */
    int q_lane = tid & 3;   /* 0..3 -> s_base = q_lane * 32 (for d_state == 128) */
    int s_base = q_lane * 32;

    __shared__ float B_sh[128], C_sh[128];

    for (int d_off = 0; d_off < hd; d_off += 64) {
        int d = d_off + d_lane;
        int active_d = (d < hd);
        float *st_ptr = ssm_state + (((size_t)run.slot * (size_t)H_ssm + (size_t)h) * (size_t)hd + (size_t)(active_d ? d : 0)) * (size_t)d_state + s_base;
        float s_reg[32];
        if (run.first_pos == 0 || !active_d) {
            #pragma unroll
            for (int j = 0; j < 32; j++) s_reg[j] = 0.0f;
        } else {
            #pragma unroll
            for (int j = 0; j < 32; j += 4) {
                float4 ld = *reinterpret_cast<const float4 *>(&st_ptr[j]);
                s_reg[j + 0] = ld.x; s_reg[j + 1] = ld.y; s_reg[j + 2] = ld.z; s_reg[j + 3] = ld.w;
            }
        }

        for (int step = 0; step < run.len; step++) {
            int t = run.start_t + step;
            const float *ca = conv_act + (size_t)t * (size_t)conv_ch;
            if (tid < d_state) {
                B_sh[tid] = ca[inner_dim + grp * d_state + tid];
                C_sh[tid] = ca[inner_dim + n_groups * d_state + grp * d_state + tid];
            }
            __syncthreads();

            float dt_raw = dt_out[(size_t)t * (size_t)H_ssm + h] + dt_b;
            float dt_val = log1pf(expf(dt_raw));
            if (dt_val < 0.001f) dt_val = 0.001f;
            if (bf16_round) dt_val = d_bf16_round(dt_val);
            float dA = expf(dt_val * A_h);

            if (active_d) {
                float xd = ca[h * hd + d];
                float acc_q = 0.0f;
                #pragma unroll
                for (int j = 0; j < 32; j++) {
                    float sv = s_reg[j] * dA + (dt_val * B_sh[s_base + j]) * xd;
                    s_reg[j] = sv;
                    acc_q += sv * C_sh[s_base + j];
                }
                acc_q += d_shfl_xor_f32(acc_q, 1);
                acc_q += d_shfl_xor_f32(acc_q, 2);
                if (q_lane == 0) {
                    y_ssm[(size_t)t * (size_t)inner_dim + h * hd + d] = D_h * xd + acc_q;
                }
            }
            __syncthreads();
        }

        if (active_d) {
            #pragma unroll
            for (int j = 0; j < 32; j += 4) {
                *reinterpret_cast<float4 *>(&st_ptr[j]) = make_float4(s_reg[j + 0], s_reg[j + 1], s_reg[j + 2], s_reg[j + 3]);
            }
        }
    }
}

__global__ void k_hg_mamba2_gated_rmsnorm(
    const float * __restrict__ zxbc, int zxbc_stride,
    const float * __restrict__ y_ssm, const float * __restrict__ mix_norm,
    int inner_dim, int norm_groups, float eps, int bf16_round,
    float * __restrict__ scan_out
) {
    int g = blockIdx.x, t = blockIdx.y, tid = threadIdx.x;
    if (g >= norm_groups) return;
    int grp_sz = inner_dim / norm_groups;
    int base = g * grp_sz;
    const float *gt_row = zxbc + (size_t)t * (size_t)zxbc_stride + base;
    const float *y_row  = y_ssm + (size_t)t * (size_t)inner_dim + base;
    const float *nw     = mix_norm + base;
    float *s_row        = scan_out + (size_t)t * (size_t)inner_dim + base;

    __shared__ float s_wsum[8];
    float ss = 0.0f;
    for (int i = tid; i < grp_sz; i += 256) {
        float gt = gt_row[i];
        float gated = y_row[i] * (gt / (1.0f + expf(-gt)));
        s_row[i] = gated;
        ss += gated * gated;
    }
    float inv = rsqrtf(d_block_sum256(ss, tid, s_wsum) * (1.0f / (float)grp_sz) + eps);
    for (int i = tid; i < grp_sz; i += 256) {
        float v = (s_row[i] * inv) * nw[i];
        s_row[i] = bf16_round ? d_bf16_round(v) : v;
    }
}

/* Generic `HG_SEQ_GQA` QK-Norm + Partial/Full/NoPE RoPE + BF16 KV Write + Optional Output-Gated Attention */
__global__ void k_hg_gqa_prep_slotted(
    float * __restrict__ q_buf, float * __restrict__ k_buf, const float * __restrict__ v_buf,
    const float * __restrict__ qn, const float * __restrict__ kn, const float * __restrict__ inv_freq,
    uint16_t * __restrict__ k_cache, uint16_t * __restrict__ v_cache,
    const int * __restrict__ d_slots, const int * __restrict__ d_pos,
    const int * __restrict__ d_mrope_pos3, const int * __restrict__ d_slot_rope_delta,
    int slot_stride,
    int Hq, int Hkv, int hd, int rot_dim, int has_gate, float eps
) {
    int h_all = blockIdx.x, t = blockIdx.y, tid = threadIdx.x; /* 256 threads */
    int is_k = (h_all >= Hq);
    int h = is_k ? (h_all - Hq) : h_all;
    int q_hstride = has_gate ? (2 * hd) : hd;
    float *vh = is_k
        ? (k_buf + ((size_t)t * (size_t)Hkv + h) * (size_t)hd)
        : (q_buf + ((size_t)t * (size_t)Hq  + h) * (size_t)q_hstride);
    const float *nw = is_k ? kn : qn;

    if (nw) {
        __shared__ float s_wsum[8];
        float ss = 0.0f;
        for (int i = tid; i < hd; i += 256) { float v = vh[i]; ss += v * v; }
        float inv = rsqrtf(d_block_sum256(ss, tid, s_wsum) * (1.0f / (float)hd) + eps);
        for (int i = tid; i < hd; i += 256) vh[i] = vh[i] * inv * nw[i];
        __syncthreads();
    }

    int slot_i = d_slots[t];
    int pos_i  = d_pos[t];
    int half   = rot_dim >> 1;
    if (half > 0 && inv_freq) {
        for (int i = tid; i < half; i += 256) {
            int r_pos = d_mrope_freq_pos(i, half, slot_i, pos_i, d_mrope_pos3, t, d_slot_rope_delta);
            float ang = (float)r_pos * inv_freq[i];
            float cs = cosf(ang), sn = sinf(ang);
            float f1 = vh[i], f2 = vh[half + i];
            vh[i]        = f1 * cs - f2 * sn;
            vh[half + i] = f2 * cs + f1 * sn;
        }
        __syncthreads();
    }

    if (is_k) {
        int kv_dim = Hkv * hd;
        size_t kv_row = (size_t)slot_i * (size_t)slot_stride + (size_t)pos_i;
        uint16_t *kc = k_cache + kv_row * (size_t)kv_dim + h * hd;
        uint16_t *vc = v_cache + kv_row * (size_t)kv_dim + h * hd;
        const float *vsrc = v_buf + ((size_t)t * (size_t)Hkv + h) * (size_t)hd;
        for (int i = tid; i < hd; i += 256) {
            kc[i] = d_f32_to_bf16_rne(vh[i]);
            vc[i] = d_f32_to_bf16_rne(vsrc[i]);
        }
    }
}

__global__ void k_hg_gqa_attn_generic_slotted(
    const float * __restrict__ q_buf,
    const uint16_t * __restrict__ k_cache, const uint16_t * __restrict__ v_cache,
    float * __restrict__ y_attn,
    const int * __restrict__ d_slots, const int * __restrict__ d_pos, int slot_stride,
    int Hq, int Hkv, int hd, int has_gate, float sc, int bf16_round
) {
    int h = blockIdx.x, t = blockIdx.y; /* 128 threads = 4 warps */
    int warp_id = threadIdx.x >> 5;
    int lane    = threadIdx.x & 31;
    int slot_i  = d_slots[t];
    int seq_len = d_pos[t] + 1;
    int kv_h    = h / (Hq / Hkv);
    int kv_dim  = Hkv * hd;
    int q_hstride = has_gate ? (2 * hd) : hd;

    size_t slot_base = (size_t)slot_i * (size_t)slot_stride * (size_t)kv_dim;
    const uint16_t *slot_k = k_cache + slot_base;
    const uint16_t *slot_v = v_cache + slot_base;
    const float *qh = q_buf + ((size_t)t * (size_t)Hq + h) * (size_t)q_hstride;
    const float *gh = qh + hd;

    float q_reg[8] = {0.f};
    float o_reg[8] = {0.f};
    for (int c = 0; c * 32 + lane < hd && c < 8; c++) q_reg[c] = qh[c * 32 + lane];

    float m_i = -1e30f, l_i = 0.0f;
    for (int pos = warp_id; pos < seq_len; pos += 4) {
        const uint16_t *kh = slot_k + (size_t)pos * (size_t)kv_dim + kv_h * hd;
        float dot = 0.0f;
        for (int c = 0; c * 32 + lane < hd && c < 8; c++) {
            dot += q_reg[c] * d_bf16_to_f32_u16(__ldg(&kh[c * 32 + lane]));
        }
        #ifdef __HIP_PLATFORM_AMD__
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_down(dot, off, 32);
        dot = __shfl(dot, 0, 32);
        #else
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_down_sync(0xffffffffu, dot, off);
        dot = __shfl_sync(0xffffffffu, dot, 0);
        #endif
        float s = dot * sc;
        float m_new = fmaxf(m_i, s);
        float alpha = expf(m_i - m_new);
        float beta  = expf(s - m_new);
        l_i = l_i * alpha + beta;
        const uint16_t *vh = slot_v + (size_t)pos * (size_t)kv_dim + kv_h * hd;
        for (int c = 0; c * 32 + lane < hd && c < 8; c++) {
            o_reg[c] = o_reg[c] * alpha + beta * d_bf16_to_f32_u16(__ldg(&vh[c * 32 + lane]));
        }
        m_i = m_new;
    }

    __shared__ float sm_m[4], sm_l[4], sm_o[4][256];
    if (lane == 0) { sm_m[warp_id] = m_i; sm_l[warp_id] = l_i; }
    for (int c = 0; c * 32 + lane < hd && c < 8; c++) sm_o[warp_id][c * 32 + lane] = o_reg[c];
    __syncthreads();

    if (warp_id == 0) {
        float m_max = fmaxf(fmaxf(sm_m[0], sm_m[1]), fmaxf(sm_m[2], sm_m[3]));
        float w_sc[4], l_sum = 0.0f;
        for (int w = 0; w < 4; w++) {
            w_sc[w] = (sm_l[w] > 0.0f) ? expf(sm_m[w] - m_max) : 0.0f;
            l_sum += sm_l[w] * w_sc[w];
        }
        float inv_l = 1.0f / (l_sum + 1e-12f);
        float *yh = y_attn + ((size_t)t * (size_t)Hq + h) * (size_t)hd;
        for (int c = 0; c * 32 + lane < hd && c < 8; c++) {
            int d = c * 32 + lane;
            float acc = (sm_o[0][d] * w_sc[0] + sm_o[1][d] * w_sc[1] + sm_o[2][d] * w_sc[2] + sm_o[3][d] * w_sc[3]) * inv_l;
            if (has_gate) acc *= (1.0f / (1.0f + expf(-gh[d])));
            yh[d] = bf16_round ? d_bf16_round(acc) : acc;
        }
    }
}

/*
 * Bit-Exact 16x KV-Reuse Grouped GQA Prefill Kernel (`hd == 256`, `Hq / Hkv == 8`, `T > 8`):
 *   Block `(kv_h, t_pair)` (`256` threads = `2` tokens x `4` pos partitions) keeps all `8` GQA query heads
 *   in registers (`q_reg[8][8]`, `o_reg[8][8]`) and stages `32` BF16 `K,V` rows into `32 KB` SMEM via
 *   coalesced `uint4` loads when both tokens share a slot (falling back per-token on mixed-slot pairs).
 *   Preserves exact per-query accumulation & 4-warp reduction order (`0 ULP` bit-identical to generic).
 */
__launch_bounds__(256, 1)
__global__ void k_hg_gqa_prefill_grouped_slotted(
    const float * __restrict__ q_buf,
    const uint16_t * __restrict__ k_cache, const uint16_t * __restrict__ v_cache,
    float * __restrict__ y_attn,
    const int * __restrict__ d_slots, const int * __restrict__ d_pos, int slot_stride, int T,
    int Hq, int Hkv, int has_gate, float sc, int bf16_round
) {
    int kv_h    = blockIdx.x;
    int t0      = (int)blockIdx.y * 2;
    int t1      = t0 + 1;
    if (kv_h >= Hkv || t0 >= T) return;

    int tid     = threadIdx.x; /* 0..255 */
    int tok_sub = tid >> 7;    /* 0 -> t0, 1 -> t1 */
    int warp_id = (tid >> 5) & 3;
    int lane    = tid & 31;
    int has_t1  = (t1 < T);
    int my_t    = tok_sub ? t1 : t0;
    int active  = (my_t < T);

    int slot0   = d_slots[t0];
    int seq0    = d_pos[t0] + 1;
    int slot1   = has_t1 ? d_slots[t1] : slot0;
    int seq1    = has_t1 ? (d_pos[t1] + 1) : 0;
    int same_slot = (!has_t1) || (slot0 == slot1);
    int my_slot = tok_sub ? slot1 : slot0;
    int my_seq  = tok_sub ? seq1  : seq0;

    int q_hstride = has_gate ? 512 : 256;
    int kv_dim    = Hkv * 256;

    float q_reg[8][8];
    float o_reg[8][8];
    float m_i[8], l_i[8];
    #pragma unroll
    for (int g = 0; g < 8; g++) {
        m_i[g] = -1e30f;
        l_i[g] = 0.0f;
        const float *qh = active ? (q_buf + ((size_t)my_t * (size_t)Hq + (kv_h * 8 + g)) * (size_t)q_hstride) : NULL;
        #pragma unroll
        for (int c = 0; c < 8; c++) {
            q_reg[g][c] = active ? qh[c * 32 + lane] : 0.0f;
            o_reg[g][c] = 0.0f;
        }
    }

    __shared__ __align__(16) union {
        struct {
            uint16_t k[32][256];
            uint16_t v[32][256];
        } kv;
        struct {
            float o[2][4][256];
            float m[2][8][4];
            float l[2][8][4];
        } red;
    } sm;

    if (same_slot) {
        int max_seq = (seq0 > seq1) ? seq0 : seq1;
        size_t s_base = (size_t)slot0 * (size_t)slot_stride * (size_t)kv_dim + (size_t)(kv_h * 256);
        const uint16_t *slot_k = k_cache + s_base;
        const uint16_t *slot_v = v_cache + s_base;

        for (int p_base = 0; p_base < max_seq; p_base += 32) {
            #pragma unroll
            for (int idx = tid; idx < 32 * 32; idx += 256) {
                int pr = idx >> 5;
                int c8 = (idx & 31) << 3;
                int gp = p_base + pr;
                if (gp < max_seq) {
                    *reinterpret_cast<uint4 *>(&sm.kv.k[pr][c8]) = __ldg(reinterpret_cast<const uint4 *>(slot_k + (size_t)gp * (size_t)kv_dim + c8));
                    *reinterpret_cast<uint4 *>(&sm.kv.v[pr][c8]) = __ldg(reinterpret_cast<const uint4 *>(slot_v + (size_t)gp * (size_t)kv_dim + c8));
                }
            }
            __syncthreads();

            for (int pr = warp_id; pr < 32; pr += 4) {
                int pos = p_base + pr;
                if (active && pos < my_seq) {
                    float kf[8], vf[8];
                    #pragma unroll
                    for (int c = 0; c < 8; c++) {
                        kf[c] = d_bf16_to_f32_u16(sm.kv.k[pr][c * 32 + lane]);
                        vf[c] = d_bf16_to_f32_u16(sm.kv.v[pr][c * 32 + lane]);
                    }
                    float dot[8];
                    #pragma unroll
                    for (int g = 0; g < 8; g++) {
                        float d_acc = 0.0f;
                        #pragma unroll
                        for (int c = 0; c < 8; c++) d_acc += q_reg[g][c] * kf[c];
                        dot[g] = d_acc;
                    }
                    #ifdef __HIP_PLATFORM_AMD__
                    for (int off = 16; off > 0; off >>= 1) {
                        #pragma unroll
                        for (int g = 0; g < 8; g++) dot[g] += __shfl_down(dot[g], off, 32);
                    }
                    #pragma unroll
                    for (int g = 0; g < 8; g++) dot[g] = __shfl(dot[g], 0, 32);
                    #else
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) {
                        #pragma unroll
                        for (int g = 0; g < 8; g++) dot[g] += __shfl_down_sync(0xffffffffu, dot[g], off);
                    }
                    #pragma unroll
                    for (int g = 0; g < 8; g++) dot[g] = __shfl_sync(0xffffffffu, dot[g], 0);
                    #endif
                    #pragma unroll
                    for (int g = 0; g < 8; g++) {
                        float s = dot[g] * sc;
                        float m_new = fmaxf(m_i[g], s);
                        float alpha = expf(m_i[g] - m_new);
                        float beta  = expf(s - m_new);
                        l_i[g] = l_i[g] * alpha + beta;
                        #pragma unroll
                        for (int c = 0; c < 8; c++) {
                            o_reg[g][c] = o_reg[g][c] * alpha + beta * vf[c];
                        }
                        m_i[g] = m_new;
                    }
                }
            }
            __syncthreads();
        }
    } else if (active) {
        size_t s_base = (size_t)my_slot * (size_t)slot_stride * (size_t)kv_dim + (size_t)(kv_h * 256);
        const uint16_t *slot_k = k_cache + s_base;
        const uint16_t *slot_v = v_cache + s_base;
        for (int pos = warp_id; pos < my_seq; pos += 4) {
            const uint16_t *kh = slot_k + (size_t)pos * (size_t)kv_dim;
            const uint16_t *vh = slot_v + (size_t)pos * (size_t)kv_dim;
            float kf[8], vf[8];
            #pragma unroll
            for (int c = 0; c < 8; c++) {
                kf[c] = d_bf16_to_f32_u16(__ldg(&kh[c * 32 + lane]));
                vf[c] = d_bf16_to_f32_u16(__ldg(&vh[c * 32 + lane]));
            }
            float dot[8];
            #pragma unroll
            for (int g = 0; g < 8; g++) {
                float d_acc = 0.0f;
                #pragma unroll
                for (int c = 0; c < 8; c++) d_acc += q_reg[g][c] * kf[c];
                dot[g] = d_acc;
            }
            #ifdef __HIP_PLATFORM_AMD__
            for (int off = 16; off > 0; off >>= 1) {
                #pragma unroll
                for (int g = 0; g < 8; g++) dot[g] += __shfl_down(dot[g], off, 32);
            }
            #pragma unroll
            for (int g = 0; g < 8; g++) dot[g] = __shfl(dot[g], 0, 32);
            #else
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                #pragma unroll
                for (int g = 0; g < 8; g++) dot[g] += __shfl_down_sync(0xffffffffu, dot[g], off);
            }
            #pragma unroll
            for (int g = 0; g < 8; g++) dot[g] = __shfl_sync(0xffffffffu, dot[g], 0);
            #endif
            #pragma unroll
            for (int g = 0; g < 8; g++) {
                float s = dot[g] * sc;
                float m_new = fmaxf(m_i[g], s);
                float alpha = expf(m_i[g] - m_new);
                float beta  = expf(s - m_new);
                l_i[g] = l_i[g] * alpha + beta;
                #pragma unroll
                for (int c = 0; c < 8; c++) {
                    o_reg[g][c] = o_reg[g][c] * alpha + beta * vf[c];
                }
                m_i[g] = m_new;
            }
        }
    }
    __syncthreads();

    if (lane == 0) {
        #pragma unroll
        for (int g = 0; g < 8; g++) {
            sm.red.m[tok_sub][g][warp_id] = m_i[g];
            sm.red.l[tok_sub][g][warp_id] = l_i[g];
        }
    }
    __syncthreads();

    #pragma unroll
    for (int g = 0; g < 8; g++) {
        #pragma unroll
        for (int c = 0; c < 8; c++) {
            sm.red.o[tok_sub][warp_id][c * 32 + lane] = o_reg[g][c];
        }
        __syncthreads();

        if (active && warp_id == 0) {
            int h = kv_h * 8 + g;
            float m0 = sm.red.m[tok_sub][g][0], m1 = sm.red.m[tok_sub][g][1];
            float m2 = sm.red.m[tok_sub][g][2], m3 = sm.red.m[tok_sub][g][3];
            float m_max = fmaxf(fmaxf(m0, m1), fmaxf(m2, m3));
            float w_sc[4], l_sum = 0.0f;
            #pragma unroll
            for (int w = 0; w < 4; w++) {
                float lw = sm.red.l[tok_sub][g][w];
                w_sc[w] = (lw > 0.0f) ? expf(sm.red.m[tok_sub][g][w] - m_max) : 0.0f;
                l_sum += lw * w_sc[w];
            }
            float inv_l = 1.0f / (l_sum + 1e-12f);
            const float *gh = q_buf + ((size_t)my_t * (size_t)Hq + h) * (size_t)q_hstride + 256;
            float *yh = y_attn + ((size_t)my_t * (size_t)Hq + h) * 256u;
            #pragma unroll
            for (int c = 0; c < 8; c++) {
                int d = c * 32 + lane;
                float acc = (sm.red.o[tok_sub][0][d] * w_sc[0] + sm.red.o[tok_sub][1][d] * w_sc[1] +
                             sm.red.o[tok_sub][2][d] * w_sc[2] + sm.red.o[tok_sub][3][d] * w_sc[3]) * inv_l;
                if (has_gate) acc *= (1.0f / (1.0f + expf(-gh[d])));
                yh[d] = bf16_round ? d_bf16_round(acc) : acc;
            }
        }
        __syncthreads();
    }
}

#define HG_FLASH_SPLITS 8
#define HG_FLASH_STRIDE 258

/*
 * Flash-Decoding 8-Split x 8-Warp GQA Kernel (`128` blocks x `256` threads = `1,024` warps saturating all 128 SMs!):
 *   Eliminates the 16-block low-occupancy bottleneck during T <= 8 decode on long 4K–32K agentic contexts.
 */
__global__ void k_hg_gqa_flash_splitk_part(
    const float * __restrict__ q_buf,
    const uint16_t * __restrict__ k_cache, const uint16_t * __restrict__ v_cache,
    float * __restrict__ d_split_out,
    const int * __restrict__ d_slots, const int * __restrict__ d_pos, int slot_stride,
    int Hq, int Hkv, int hd, int has_gate, float sc
) {
    int h  = blockIdx.x;
    int sp = blockIdx.y;
    int t  = blockIdx.z;
    int warp_id = threadIdx.x >> 5; /* 0..7 */
    int lane    = threadIdx.x & 31; /* 0..31 */

    int slot_i  = d_slots[t];
    int seq_len = d_pos[t] + 1;
    int kv_h    = h / (Hq / Hkv);
    int kv_dim  = Hkv * hd;
    int q_hstride = has_gate ? (2 * hd) : hd;

    size_t slot_base = (size_t)slot_i * (size_t)slot_stride * (size_t)kv_dim;
    const uint16_t *slot_k = k_cache + slot_base;
    const uint16_t *slot_v = v_cache + slot_base;
    const float *qh = q_buf + ((size_t)t * (size_t)Hq + h) * (size_t)q_hstride;

    float q_reg[8] = {0.f};
    float o_reg[8] = {0.f};
    for (int c = 0; c * 32 + lane < hd && c < 8; c++) q_reg[c] = qh[c * 32 + lane];

    float m_i = -1e30f, l_i = 0.0f;
    int g_wid = sp * 8 + warp_id;
    int g_stride = HG_FLASH_SPLITS * 8;
    for (int pos = g_wid; pos < seq_len; pos += g_stride) {
        const uint16_t *kh = slot_k + (size_t)pos * (size_t)kv_dim + kv_h * hd;
        float dot = 0.0f;
        for (int c = 0; c * 32 + lane < hd && c < 8; c++) {
            dot += q_reg[c] * d_bf16_to_f32_u16(__ldg(&kh[c * 32 + lane]));
        }
        #ifdef __HIP_PLATFORM_AMD__
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_down(dot, off, 32);
        dot = __shfl(dot, 0, 32);
        #else
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_down_sync(0xffffffffu, dot, off);
        dot = __shfl_sync(0xffffffffu, dot, 0);
        #endif
        float s = dot * sc;
        float m_new = fmaxf(m_i, s);
        float alpha = expf(m_i - m_new);
        float beta  = expf(s - m_new);
        l_i = l_i * alpha + beta;
        const uint16_t *vh = slot_v + (size_t)pos * (size_t)kv_dim + kv_h * hd;
        for (int c = 0; c * 32 + lane < hd && c < 8; c++) {
            o_reg[c] = o_reg[c] * alpha + beta * d_bf16_to_f32_u16(__ldg(&vh[c * 32 + lane]));
        }
        m_i = m_new;
    }

    __shared__ float sm_m[8], sm_l[8], sm_o[8][256];
    if (lane == 0) { sm_m[warp_id] = m_i; sm_l[warp_id] = l_i; }
    for (int c = 0; c * 32 + lane < hd && c < 8; c++) sm_o[warp_id][c * 32 + lane] = o_reg[c];
    __syncthreads();

    float *dst = d_split_out + (((size_t)t * (size_t)Hq + h) * HG_FLASH_SPLITS + sp) * HG_FLASH_STRIDE;
    float m_blk = -1e30f;
    for (int w = 0; w < 8; w++) {
        if (sm_l[w] > 0.0f) m_blk = fmaxf(m_blk, sm_m[w]);
    }
    float w_sc[8], l_blk = 0.0f;
    for (int w = 0; w < 8; w++) {
        w_sc[w] = (sm_l[w] > 0.0f) ? expf(sm_m[w] - m_blk) : 0.0f;
        l_blk += sm_l[w] * w_sc[w];
    }
    if (threadIdx.x == 0) {
        dst[0] = m_blk;
        dst[1] = l_blk;
    }
    for (int d = threadIdx.x; d < hd; d += 256) {
        float acc_d = 0.0f;
        for (int w = 0; w < 8; w++) acc_d += sm_o[w][d] * w_sc[w];
        dst[2 + d] = acc_d;
    }
}

__global__ void k_hg_gqa_flash_splitk_reduce(
    const float * __restrict__ q_buf,
    const float * __restrict__ d_split_out,
    float * __restrict__ y_attn,
    int Hq, int hd, int has_gate, int bf16_round
) {
    int h = blockIdx.x;
    int t = blockIdx.y;
    int tid = threadIdx.x;
    int q_hstride = has_gate ? (2 * hd) : hd;
    const float *gh = q_buf + ((size_t)t * (size_t)Hq + h) * (size_t)q_hstride + hd;
    const float *src = d_split_out + ((size_t)t * (size_t)Hq + h) * HG_FLASH_SPLITS * HG_FLASH_STRIDE;

    float m_sp[HG_FLASH_SPLITS], l_sp[HG_FLASH_SPLITS];
    float m_max = -1e30f;
    for (int sp = 0; sp < HG_FLASH_SPLITS; sp++) {
        m_sp[sp] = src[sp * HG_FLASH_STRIDE + 0];
        l_sp[sp] = src[sp * HG_FLASH_STRIDE + 1];
        if (l_sp[sp] > 0.0f) m_max = fmaxf(m_max, m_sp[sp]);
    }
    float w_sp[HG_FLASH_SPLITS], l_tot = 0.0f;
    for (int sp = 0; sp < HG_FLASH_SPLITS; sp++) {
        w_sp[sp] = (l_sp[sp] > 0.0f) ? expf(m_sp[sp] - m_max) : 0.0f;
        l_tot += l_sp[sp] * w_sp[sp];
    }
    float inv_l = 1.0f / (l_tot + 1e-12f);
    float *yh = y_attn + ((size_t)t * (size_t)Hq + h) * (size_t)hd;
    for (int d = tid; d < hd; d += 256) {
        float acc = 0.0f;
        for (int sp = 0; sp < HG_FLASH_SPLITS; sp++) {
            acc += src[sp * HG_FLASH_STRIDE + 2 + d] * w_sp[sp];
        }
        acc *= inv_l;
        if (has_gate) acc *= (1.0f / (1.0f + expf(-gh[d])));
        yh[d] = bf16_round ? d_bf16_round(acc) : acc;
    }
}

/*
 * Multi-SM Coalesced MoE Router (`k_hg_moe_router_dots` + `k_hg_moe_router_topk`):
 *   Spreads `E <= 1024` expert gate dot-products across `(E + 7) / 8` SMs in parallel (`32..128` blocks
 *   instead of 1 SM!) and parallelizes softmax/sigmoid + Top-K selection across all 256 threads!
 */
__global__ void k_hg_moe_router_dots(
    const float * __restrict__ u, const float * __restrict__ gate_w,
    int D, int E_cnt, int T, float * __restrict__ r_logits
) {
    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int e = blockIdx.x * 8 + wid;
    int t = blockIdx.y;
    if (e >= E_cnt || t >= T) return;

    const float *xt = u + (size_t)t * D;
    const float *gw = gate_w + (size_t)e * D;
    float acc = 0.0f;
    for (int d = lane; d < D; d += 32) acc += xt[d] * __ldg(&gw[d]);
    #pragma unroll
    for (int m = 16; m > 0; m >>= 1) acc += d_shfl_xor_f32(acc, m);
    if (lane == 0) r_logits[(size_t)t * E_cnt + e] = acc;
}

__global__ void k_hg_moe_router_topk(
    const float * __restrict__ r_logits, const float * __restrict__ gate_b,
    int E_cnt, int top_k, int router_mode, float routed_scale,
    int * __restrict__ pair_tok, int * __restrict__ pair_slot, float * __restrict__ pair_w
) {
    int t = blockIdx.x, tid = threadIdx.x;
    int wid = tid >> 5, lane = tid & 31;
    __shared__ float s_score[1024];
    __shared__ float s_choice[1024];
    __shared__ float s_wv[8];
    __shared__ int   s_wi[8];

    int lim_e = E_cnt <= 1024 ? E_cnt : 1024;
    const float *rl = r_logits + (size_t)t * E_cnt;

    if (router_mode == 1) {
        for (int e = tid; e < lim_e; e += 256) {
            float sc = 1.0f / (1.0f + expf(-rl[e]));
            s_score[e]  = sc;
            s_choice[e] = sc + (gate_b ? gate_b[e] : 0.0f);
        }
        __syncthreads();
    } else {
        float lmax = -1e30f;
        for (int e = tid; e < lim_e; e += 256) {
            float v = rl[e] + (gate_b ? gate_b[e] : 0.0f);
            s_score[e] = v;
            if (v > lmax) lmax = v;
        }
        #pragma unroll
        for (int m = 16; m > 0; m >>= 1) lmax = fmaxf(lmax, d_shfl_xor_f32(lmax, m));
        if (lane == 0) s_wv[wid] = lmax;
        __syncthreads();
        float gmax = fmaxf(fmaxf(fmaxf(s_wv[0], s_wv[1]), fmaxf(s_wv[2], s_wv[3])),
                           fmaxf(fmaxf(s_wv[4], s_wv[5]), fmaxf(s_wv[6], s_wv[7])));
        float lsum = 0.0f;
        for (int e = tid; e < lim_e; e += 256) {
            float ev = expf(s_score[e] - gmax);
            s_score[e] = ev;
            lsum += ev;
        }
        __syncthreads();
        float psum = d_block_sum256(lsum, tid, s_wv);
        float inv_p = 1.0f / (psum + 1e-12f);
        for (int e = tid; e < lim_e; e += 256) {
            float p = s_score[e] * inv_p;
            s_score[e] = p;
            s_choice[e] = p;
        }
        __syncthreads();
    }

    int k_lim = top_k < lim_e ? top_k : lim_e;
    if (k_lim > 32) k_lim = 32;
    __shared__ int   s_sel_e[32];
    __shared__ float s_sel_w[32];

    for (int k = 0; k < k_lim; k++) {
        float bv = -1e30f;
        int   be = 1024;
        for (int e = tid; e < lim_e; e += 256) {
            float cv = s_choice[e];
            if (cv > bv || (cv == bv && e < be)) { bv = cv; be = e; }
        }
        #pragma unroll
        for (int m = 16; m > 0; m >>= 1) {
            float ov = d_shfl_xor_f32(bv, m);
            #ifdef __HIP_PLATFORM_AMD__
            int oe = __shfl_xor(be, m, 32);
            #else
            int oe = __shfl_xor_sync(0xffffffffu, be, m);
            #endif
            if (ov > bv || (ov == bv && oe < be)) { bv = ov; be = oe; }
        }
        if (lane == 0) { s_wv[wid] = bv; s_wi[wid] = be; }
        __syncthreads();
        if (tid == 0) {
            float win_v = s_wv[0];
            int   win_e = s_wi[0];
            for (int w = 1; w < 8; w++) {
                if (s_wv[w] > win_v || (s_wv[w] == win_v && s_wi[w] < win_e)) {
                    win_v = s_wv[w]; win_e = s_wi[w];
                }
            }
            s_sel_e[k] = win_e;
            s_sel_w[k] = s_score[win_e];
            s_choice[win_e] = -1e30f;
        }
        __syncthreads();
    }

    if (tid == 0) {
        float wsum = 0.0f;
        for (int k = 0; k < k_lim; k++) wsum += s_sel_w[k];
        for (int k = 0; k < k_lim; k++) s_sel_w[k] = (s_sel_w[k] / (wsum + 1e-12f)) * routed_scale;
        if (router_mode == 1) {
            for (int i = 1; i < k_lim; i++) {
                int ke = s_sel_e[i]; float kw = s_sel_w[i]; int j = i - 1;
                while (j >= 0 && s_sel_e[j] > ke) { s_sel_e[j + 1] = s_sel_e[j]; s_sel_w[j + 1] = s_sel_w[j]; j--; }
                s_sel_e[j + 1] = ke; s_sel_w[j + 1] = kw;
            }
        }
        int base = t * top_k;
        for (int k = 0; k < k_lim; k++) {
            pair_tok[base + k]  = t;
            pair_slot[base + k] = s_sel_e[k];
            pair_w[base + k]    = s_sel_w[k];
        }
        for (int k = k_lim; k < top_k; k++) {
            pair_tok[base + k] = t; pair_slot[base + k] = 0; pair_w[base + k] = 0.0f;
        }
    }
}

__global__ void k_moe_pairs_down_det(
    const uint8_t * __restrict__ exp_base, size_t exp_stride, size_t dn_blob_off,
    int R_dn, int K_dn, int bits, int bf16_dn_round,
    const int8_t * __restrict__ Z_q, const float * __restrict__ Z_sc,
    const int * __restrict__ pair_slot, const float * __restrict__ pair_w,
    float * __restrict__ out_pair, int n_pairs
) {
    int rg = blockIdx.x, p = blockIdx.y;
    if (rg >= (R_dn >> 4) || p >= n_pairs) return;
    int slot = pair_slot[p];
    int nb   = K_dn >> 7;
    size_t bstride = (bits == 2) ? 512u : 1024u;

    const uint8_t  *dn  = exp_base + (size_t)slot * exp_stride + dn_blob_off;
    const uint16_t *wsc = reinterpret_cast<const uint16_t *>(dn + 8u + (size_t)K_dn * 4u) + (size_t)rg * nb * 16;
    const uint8_t  *wt  = dn + 8u + (size_t)K_dn * 4u + (size_t)R_dn * nb * 2u + (size_t)rg * nb * bstride;

    int warp_id = threadIdx.x >> 5;
    int lane    = threadIdx.x & 31;
    int r       = lane & 15;
    int sub     = lane >> 4;
    int my_lut_u8 = (int)(uint8_t)c_lut16_acc[r];
    const int lut4_pk = 0x7F26DA81;
    const int *zp_base = reinterpret_cast<const int *>(Z_q + (size_t)p * K_dn);

    float vs = 0.0f;
    for (int b = warp_id; b < nb; b += 4) {
        const uint32_t *wb32 = reinterpret_cast<const uint32_t *>(wt + (size_t)b * bstride);
        float ws = d_fp16_f32(__ldg(&wsc[b * 16 + r]));
        int acc = 0;
        if (bits == 4) {
            #pragma unroll
            for (int it = 0; it < 8; it++) {
                uint32_t pk = __ldg(&wb32[it * 32 + lane]);
                int s = (it << 1) + sub;
                acc = d_dp4a(d_lut16_lo(pk, my_lut_u8), __ldg(&zp_base[b * 32 + 2 * s + 0]), acc);
                acc = d_dp4a(d_lut16_hi(pk, my_lut_u8), __ldg(&zp_base[b * 32 + 2 * s + 1]), acc);
            }
        } else {
            #pragma unroll
            for (int it = 0; it < 4; it++) {
                uint32_t pk = __ldg(&wb32[it * 32 + lane]);
                int s = (it << 1) + sub;
                acc = d_dp4a(d_lut4_crumb(pk, 0, lut4_pk), __ldg(&zp_base[b * 32 + 4 * s + 0]), acc);
                acc = d_dp4a(d_lut4_crumb(pk, 2, lut4_pk), __ldg(&zp_base[b * 32 + 4 * s + 1]), acc);
                acc = d_dp4a(d_lut4_crumb(pk, 4, lut4_pk), __ldg(&zp_base[b * 32 + 4 * s + 2]), acc);
                acc = d_dp4a(d_lut4_crumb(pk, 6, lut4_pk), __ldg(&zp_base[b * 32 + 4 * s + 3]), acc);
            }
        }
        int sum32 = acc + d_shfl_xor_16(acc);
        if (sub == 0) vs += (float)sum32 * (ws * Z_sc[p * nb + b]);
    }
    __shared__ float sm[4][16];
    if (sub == 0) sm[warp_id][r] = vs;
    __syncthreads();
    if (warp_id == 0 && sub == 0) {
        float tot = (sm[0][r] + sm[1][r]) + (sm[2][r] + sm[3][r]);
        if (bf16_dn_round) tot = d_bf16_round(tot);
        out_pair[(size_t)p * R_dn + rg * 16 + r] = tot * pair_w[p];
    }
}

/*
 * High-Occupancy Expert-Grouped HG4 MoE Down-Projection (`B_E <= 4`, `1 KB` SMEM, 64 regs -> 100% SM occupancy,
 * `0 ULP` bit-identical on active pairs; canonical `+0.0f` on zero-weight padding pairs).
 */
__global__ void k_moe_grouped_down_det_4(
    const uint8_t * __restrict__ exp_base, size_t exp_stride, size_t dn_blob_off,
    int R_dn, int K_dn, int bits, int bf16_dn_round,
    const int8_t * __restrict__ Z_q, const float * __restrict__ Z_sc,
    const float * __restrict__ pair_w,
    const int * __restrict__ d_sorted_p,
    const int * __restrict__ d_bkt_slot, const int * __restrict__ d_bkt_off,
    const int * __restrict__ d_bkt_cnt, const int * __restrict__ d_num_bkts,
    float * __restrict__ out_pair
) {
    int rg = blockIdx.x, bi = blockIdx.y;
    if (rg >= (R_dn >> 4) || bi >= __ldg(d_num_bkts)) return;
    int slot  = d_bkt_slot[bi];
    int b_off = d_bkt_off[bi];
    int cnt   = d_bkt_cnt[bi];
    int tid   = threadIdx.x; /* 128 threads */

    if (slot < 0) {
        if (tid < 16) {
            for (int m = 0; m < cnt; m++) {
                int p = d_sorted_p[b_off + m];
                out_pair[(size_t)p * R_dn + rg * 16 + tid] = 0.0f;
            }
        }
        return;
    }

    int p0 = d_sorted_p[b_off + 0];
    int p1 = (cnt > 1) ? d_sorted_p[b_off + 1] : p0;
    int p2 = (cnt > 2) ? d_sorted_p[b_off + 2] : p0;
    int p3 = (cnt > 3) ? d_sorted_p[b_off + 3] : p0;

    const int *zp0 = reinterpret_cast<const int *>(Z_q + (size_t)p0 * K_dn);
    const int *zp1 = reinterpret_cast<const int *>(Z_q + (size_t)p1 * K_dn);
    const int *zp2 = reinterpret_cast<const int *>(Z_q + (size_t)p2 * K_dn);
    const int *zp3 = reinterpret_cast<const int *>(Z_q + (size_t)p3 * K_dn);

    int nb = K_dn >> 7;
    size_t bstride = (bits == 2) ? 512u : 1024u;
    const uint8_t  *dn  = exp_base + (size_t)slot * exp_stride + dn_blob_off;
    const uint16_t *wsc = reinterpret_cast<const uint16_t *>(dn + 8u + (size_t)K_dn * 4u) + (size_t)rg * nb * 16;
    const uint8_t  *wt  = dn + 8u + (size_t)K_dn * 4u + (size_t)R_dn * nb * 2u + (size_t)rg * nb * bstride;

    int warp_id = tid >> 5;
    int lane    = tid & 31;
    int r       = lane & 15;
    int sub     = lane >> 4;
    int my_lut_u8 = (int)(uint8_t)c_lut16_acc[r];
    const int lut4_pk = 0x7F26DA81;

    float vs0 = 0.0f, vs1 = 0.0f, vs2 = 0.0f, vs3 = 0.0f;
    for (int b = warp_id; b < nb; b += 4) {
        const uint32_t *wb32 = reinterpret_cast<const uint32_t *>(wt + (size_t)b * bstride);
        float ws = d_fp16_f32(__ldg(&wsc[b * 16 + r]));
        int a0 = 0, a1 = 0, a2 = 0, a3 = 0;

        if (bits == 4) {
            #pragma unroll
            for (int it = 0; it < 8; it++) {
                uint32_t pk = __ldg(&wb32[it * 32 + lane]);
                int w0 = d_lut16_lo(pk, my_lut_u8);
                int w1 = d_lut16_hi(pk, my_lut_u8);
                int col = b * 32 + (((it << 1) + sub) << 1);
                a0 = d_dp4a(w0, __ldg(&zp0[col + 0]), a0);
                a0 = d_dp4a(w1, __ldg(&zp0[col + 1]), a0);
                if (cnt > 1) {
                    a1 = d_dp4a(w0, __ldg(&zp1[col + 0]), a1);
                    a1 = d_dp4a(w1, __ldg(&zp1[col + 1]), a1);
                }
                if (cnt > 2) {
                    a2 = d_dp4a(w0, __ldg(&zp2[col + 0]), a2);
                    a2 = d_dp4a(w1, __ldg(&zp2[col + 1]), a2);
                }
                if (cnt > 3) {
                    a3 = d_dp4a(w0, __ldg(&zp3[col + 0]), a3);
                    a3 = d_dp4a(w1, __ldg(&zp3[col + 1]), a3);
                }
            }
        } else {
            #pragma unroll
            for (int it = 0; it < 4; it++) {
                uint32_t pk = __ldg(&wb32[it * 32 + lane]);
                int w0 = d_lut4_crumb(pk, 0, lut4_pk);
                int w1 = d_lut4_crumb(pk, 2, lut4_pk);
                int w2 = d_lut4_crumb(pk, 4, lut4_pk);
                int w3 = d_lut4_crumb(pk, 6, lut4_pk);
                int col = b * 32 + (((it << 1) + sub) << 2);
                a0 = d_dp4a(w0, __ldg(&zp0[col + 0]), a0); a0 = d_dp4a(w1, __ldg(&zp0[col + 1]), a0);
                a0 = d_dp4a(w2, __ldg(&zp0[col + 2]), a0); a0 = d_dp4a(w3, __ldg(&zp0[col + 3]), a0);
                if (cnt > 1) {
                    a1 = d_dp4a(w0, __ldg(&zp1[col + 0]), a1); a1 = d_dp4a(w1, __ldg(&zp1[col + 1]), a1);
                    a1 = d_dp4a(w2, __ldg(&zp1[col + 2]), a1); a1 = d_dp4a(w3, __ldg(&zp1[col + 3]), a1);
                }
                if (cnt > 2) {
                    a2 = d_dp4a(w0, __ldg(&zp2[col + 0]), a2); a2 = d_dp4a(w1, __ldg(&zp2[col + 1]), a2);
                    a2 = d_dp4a(w2, __ldg(&zp2[col + 2]), a2); a2 = d_dp4a(w3, __ldg(&zp2[col + 3]), a2);
                }
                if (cnt > 3) {
                    a3 = d_dp4a(w0, __ldg(&zp3[col + 0]), a3); a3 = d_dp4a(w1, __ldg(&zp3[col + 1]), a3);
                    a3 = d_dp4a(w2, __ldg(&zp3[col + 2]), a3); a3 = d_dp4a(w3, __ldg(&zp3[col + 3]), a3);
                }
            }
        }
        int s0 = a0 + d_shfl_xor_16(a0);
        int s1 = a1 + d_shfl_xor_16(a1);
        int s2 = a2 + d_shfl_xor_16(a2);
        int s3 = a3 + d_shfl_xor_16(a3);
        if (sub == 0) {
            vs0 += (float)s0 * (ws * Z_sc[p0 * nb + b]);
            if (cnt > 1) vs1 += (float)s1 * (ws * Z_sc[p1 * nb + b]);
            if (cnt > 2) vs2 += (float)s2 * (ws * Z_sc[p2 * nb + b]);
            if (cnt > 3) vs3 += (float)s3 * (ws * Z_sc[p3 * nb + b]);
        }
    }

    __shared__ float sm[4][4][16]; /* 1,024 B SMEM */
    if (sub == 0) {
        sm[0][warp_id][r] = vs0;
        sm[1][warp_id][r] = vs1;
        sm[2][warp_id][r] = vs2;
        sm[3][warp_id][r] = vs3;
    }
    __syncthreads();

    if (sub == 0 && warp_id < cnt) {
        int out_p = (warp_id == 0) ? p0 : ((warp_id == 1) ? p1 : ((warp_id == 2) ? p2 : p3));
        float tot = (sm[warp_id][0][r] + sm[warp_id][1][r]) + (sm[warp_id][2][r] + sm[warp_id][3][r]);
        if (bf16_dn_round) tot = d_bf16_round(tot);
        out_pair[(size_t)out_p * R_dn + rg * 16 + r] = tot * pair_w[out_p];
    }
}

static void free_hg_dev_mat(dev_hg_mat_t *m) {
    if (!m->present) return;
    if (m->d_pre_diag) cudaFree(m->d_pre_diag);
    if (m->d_scales)   cudaFree(m->d_scales);
    if (m->d_tiles)    cudaFree(m->d_tiles);
    memset(m, 0, sizeof(*m));
}

static int upload_hg_dev_mat(hg_engine_gpu_ctx_t *C, const hg_mat_desc_t *src, dev_hg_mat_t *dst) {
    memset(dst, 0, sizeof(*dst));
    if (!src || !src->tiles || src->R == 0 || src->K == 0) return 1;
    dst->R = src->R; dst->K = src->K; dst->bits = src->bits;
    if (src->K > C->max_k) C->max_k = src->K;
    size_t nb = (size_t)(src->K >> 7);
    size_t bstride = (src->bits == 8u) ? 2048u : ((src->bits == 2u) ? 512u : 1024u);
    size_t pd_b = (size_t)src->K * sizeof(float);
    size_t sc_b = (size_t)src->R * nb * sizeof(uint16_t);
    size_t tl_b = (size_t)(src->R >> 4) * nb * bstride;
    if (cudaMalloc(&dst->d_pre_diag, pd_b) != cudaSuccess ||
        cudaMalloc(&dst->d_scales,   sc_b) != cudaSuccess ||
        cudaMalloc(&dst->d_tiles,    tl_b) != cudaSuccess) {
        cudaGetLastError();
        free_hg_dev_mat(dst);
        return 0;
    }
    cudaMemcpy(dst->d_pre_diag, src->pre_diag,    pd_b, cudaMemcpyHostToDevice);
    cudaMemcpy(dst->d_scales,   src->scales_fp16, sc_b, cudaMemcpyHostToDevice);
    cudaMemcpy(dst->d_tiles,    src->tiles,       tl_b, cudaMemcpyHostToDevice);
    if (tl_b >= (16u << 20)) {
        release_host_pages(src->tiles, tl_b);
        release_host_pages(src->scales_fp16, sc_b);
    }
    dst->present = 1;
    return 1;
}

static void hg_dev_matmul(
    hg_engine_gpu_ctx_t *C, const dev_hg_mat_t *M, const float *d_x, float *d_y, int T, int act_mode, cudaStream_t st
) {
    int nb = (int)(M->K >> 7);
    k_hg_int32_rot_quant<<<dim3((unsigned int)nb, (unsigned int)T), 128, 0, st>>>(
        d_x, M->d_pre_diag, T, (int)M->K, C->d_xq, C->d_xsc
    );
    if (act_mode == 0) {
        launch_dev_hg_16r(
            M->d_tiles, M->d_scales, NULL, (int)M->R, (int)M->R, (int)M->K, (int)M->bits, 0,
            C->d_xq, C->d_xsc, d_y, T, st
        );
    } else if (act_mode == 4 && T >= 12) {
        launch_dev_hg_16r(
            M->d_tiles, M->d_scales, NULL, (int)M->R, (int)M->R, (int)M->K, (int)M->bits, 0,
            C->d_xq, C->d_xsc, d_y, T, st
        );
        int tot = T * (int)M->R;
        k_hg_round_bf16_inplace<<<(tot + 255) / 256, 256, 0, st>>>(d_y, tot);
    } else {
        k_hg_accel_16r<<<dim3(M->R >> 4, (unsigned int)((T + 3) >> 2)), 256, 0, st>>>(
            M->d_tiles, M->d_scales, (int)M->R, (int)M->K, (int)M->bits,
            C->d_xq, C->d_xsc, d_y, T, act_mode
        );
    }
}

static void destroy_hg_graphs_locked(hg_engine_gpu_ctx_t *C) {
#ifndef __HIP_PLATFORM_AMD__
    for (int i = 0; i < 8; i++) {
        if (C->graphs[i].ready) {
            cudaGraphExecDestroy(C->graphs[i].exec);
            cudaGraphDestroy(C->graphs[i].graph);
        }
        memset(&C->graphs[i], 0, sizeof(C->graphs[i]));
    }
    for (int i = 0; i < 4; i++) {
        if (C->mtp.graphs[i].ready) {
            cudaGraphExecDestroy(C->mtp.graphs[i].exec);
            cudaGraphDestroy(C->mtp.graphs[i].graph);
        }
        memset(&C->mtp.graphs[i], 0, sizeof(C->mtp.graphs[i]));
    }
#else
    (void)C;
#endif
}

static void free_dev_hg_layer_fields(dev_hg_layer_t *L) {
    if (L->d_in_ln) cudaFree(L->d_in_ln);
    if (L->d_post_ln) cudaFree(L->d_post_ln);
    if (L->d_qn) cudaFree(L->d_qn);
    if (L->d_kn) cudaFree(L->d_kn);
    free_hg_dev_mat(&L->q); free_hg_dev_mat(&L->k); free_hg_dev_mat(&L->v); free_hg_dev_mat(&L->o);
    if (L->d_k_cache) cudaFree(L->d_k_cache);
    if (L->d_v_cache) cudaFree(L->d_v_cache);
    if (L->d_conv_w) cudaFree(L->d_conv_w);
    if (L->d_conv_b) cudaFree(L->d_conv_b);
    if (L->d_a_w) cudaFree(L->d_a_w);
    if (L->d_b_w) cudaFree(L->d_b_w);
    if (L->d_neg_exp_A) cudaFree(L->d_neg_exp_A);
    if (L->d_dt_bias) cudaFree(L->d_dt_bias);
    if (L->d_D_skip) cudaFree(L->d_D_skip);
    if (L->d_sub_norm) cudaFree(L->d_sub_norm);
    free_hg_dev_mat(&L->qkv); free_hg_dev_mat(&L->z); free_hg_dev_mat(&L->dt_proj); free_hg_dev_mat(&L->seq_out);
    if (L->d_rec_state) cudaFree(L->d_rec_state);
    if (L->d_conv_hist) cudaFree(L->d_conv_hist);
    if (L->d_gate_w) cudaFree(L->d_gate_w);
    if (L->d_gate_b) cudaFree(L->d_gate_b);
    if (L->d_sh_g) cudaFree(L->d_sh_g);
    if (L->d_pre_diag_up) cudaFree(L->d_pre_diag_up);
    if (L->d_exp_base) cudaFree(L->d_exp_base);
    free_hg_dev_mat(&L->fc1); free_hg_dev_mat(&L->fc2); free_hg_dev_mat(&L->sh_up); free_hg_dev_mat(&L->sh_dn);
    if (L->d_attn_hc_norm) cudaFree(L->d_attn_hc_norm);
    if (L->d_attn_hc_inj) cudaFree(L->d_attn_hc_inj);
    free_hg_dev_mat(&L->attn_hc_dn); free_hg_dev_mat(&L->attn_hc_up);
    if (L->d_mlp_hc_norm) cudaFree(L->d_mlp_hc_norm);
    if (L->d_mlp_hc_inj) cudaFree(L->d_mlp_hc_inj);
    free_hg_dev_mat(&L->mlp_hc_dn); free_hg_dev_mat(&L->mlp_hc_up);
    if (L->d_ple_norm_key) cudaFree(L->d_ple_norm_key);
    if (L->d_ple_norm_query) cudaFree(L->d_ple_norm_query);
    if (L->d_ple_norm_conv) cudaFree(L->d_ple_norm_conv);
    if (L->d_ple_conv_w) cudaFree(L->d_ple_conv_w);
    if (L->d_ple_conv_hist) cudaFree(L->d_ple_conv_hist);
    free_hg_dev_mat(&L->ple_key_proj); free_hg_dev_mat(&L->ple_val_proj);
    if (L->d_qsa_qn) cudaFree(L->d_qsa_qn);
    if (L->d_qsa_kn) cudaFree(L->d_qsa_kn);
    if (L->d_qsa_tail) cudaFree(L->d_qsa_tail);
    if (L->d_qsa_k_comp) cudaFree(L->d_qsa_k_comp);
    free_hg_dev_mat(&L->qsa_qk_proj);
    if (L->d_snap_rec) cudaFree(L->d_snap_rec);
    if (L->d_snap_conv) cudaFree(L->d_snap_conv);
    if (L->d_snap_ple) cudaFree(L->d_snap_ple);
    if (L->d_snap_qsa_tail) cudaFree(L->d_snap_qsa_tail);
    if (L->d_snap_k) cudaFree(L->d_snap_k);
    if (L->d_snap_v) cudaFree(L->d_snap_v);
    if (L->d_snap_qsa_comp) cudaFree(L->d_snap_qsa_comp);
    if (L->d_ver_rec_t0) cudaFree(L->d_ver_rec_t0);
    if (L->d_ver_conv_t0) cudaFree(L->d_ver_conv_t0);
    if (L->d_ver_ple_t0) cudaFree(L->d_ver_ple_t0);
    if (L->d_ver_qsa_tail_t0) cudaFree(L->d_ver_qsa_tail_t0);
    memset(L, 0, sizeof(*L));
}

static void free_hg_mtp_locked(hg_engine_gpu_ctx_t *C) {
#ifndef __HIP_PLATFORM_AMD__
    for (int i = 0; i < 4; i++) {
        if (C->mtp.graphs[i].ready) {
            cudaGraphExecDestroy(C->mtp.graphs[i].exec);
            cudaGraphDestroy(C->mtp.graphs[i].graph);
        }
        memset(&C->mtp.graphs[i], 0, sizeof(C->mtp.graphs[i]));
    }
#endif
    if (C->mtp.d_pre_fce) cudaFree(C->mtp.d_pre_fce);
    if (C->mtp.d_pre_fch) cudaFree(C->mtp.d_pre_fch);
    free_hg_dev_mat(&C->mtp.fce);
    free_hg_dev_mat(&C->mtp.fch);
    free_dev_hg_layer_fields(&C->mtp.layer);
    if (C->mtp.d_final_hc_norm) cudaFree(C->mtp.d_final_hc_norm);
    free_hg_dev_mat(&C->mtp.final_hc_dn);
    free_hg_dev_mat(&C->mtp.final_hc_up);
    if (C->mtp.d_prev_x_hc) cudaFree(C->mtp.d_prev_x_hc);
    if (C->mtp.d_snap_prev_x_hc) cudaFree(C->mtp.d_snap_prev_x_hc);
    if (C->mtp.d_hid_in) cudaFree(C->mtp.d_hid_in);
    memset(&C->mtp, 0, sizeof(C->mtp));
    if (C->layers) {
        for (int l = 0; l < C->n_layers; l++) {
            dev_hg_layer_t *L = &C->layers[l];
            if (L->d_ver_rec_t0) { cudaFree(L->d_ver_rec_t0); L->d_ver_rec_t0 = NULL; }
            if (L->d_ver_conv_t0) { cudaFree(L->d_ver_conv_t0); L->d_ver_conv_t0 = NULL; }
            if (L->d_ver_ple_t0) { cudaFree(L->d_ver_ple_t0); L->d_ver_ple_t0 = NULL; }
            if (L->d_ver_qsa_tail_t0) { cudaFree(L->d_ver_qsa_tail_t0); L->d_ver_qsa_tail_t0 = NULL; }
        }
    }
}

static void free_hg_engine_ctx_locked(hg_engine_gpu_ctx_t *C) {
    cudaSetDevice(C->dev);
    destroy_hg_graphs_locked(C);
    free_hg_mtp_locked(C);
    if (C->layers) {
        for (int l = 0; l < C->n_layers; l++) {
            free_dev_hg_layer_fields(&C->layers[l]);
        }
        free(C->layers);
    }
    free_hg_dev_mat(&C->emb_mat);
    free_hg_dev_mat(&C->lm_mat);
    free_hg_dev_mat(&C->final_hc_dn);
    free_hg_dev_mat(&C->final_hc_up);
    if (C->d_final_hc_norm) cudaFree(C->d_final_hc_norm);
    if (C->d_norm_w) cudaFree(C->d_norm_w);
    if (C->d_inv_freq) cudaFree(C->d_inv_freq);
    if (C->d_conscience_ln_w) cudaFree(C->d_conscience_ln_w);
    if (C->d_conscience_ln_b) cudaFree(C->d_conscience_ln_b);
    if (C->d_conscience_a) cudaFree(C->d_conscience_a);
    if (C->d_conscience_b) cudaFree(C->d_conscience_b);
    if (C->d_soft_in) cudaFree(C->d_soft_in);
    if (C->d_mrope_pos3) cudaFree(C->d_mrope_pos3);
    if (C->d_slot_rope_delta) cudaFree(C->d_slot_rope_delta);
    if (C->h_mrope_user_pos3) free(C->h_mrope_user_pos3);
    if (C->d_l39_last) cudaFree(C->d_l39_last);
    if (C->d_step_meta) cudaFree(C->d_step_meta);
    if (C->h_step_pin) cudaFreeHost(C->h_step_pin);
    if (C->d_sample_params) cudaFree(C->d_sample_params);
    if (C->h_sample_pin) cudaFreeHost(C->h_sample_pin);
    if (C->d_sample_cand_v) cudaFree(C->d_sample_cand_v);
    if (C->d_sample_cand_i) cudaFree(C->d_sample_cand_i);
    if (C->d_ple_in) cudaFree(C->d_ple_in);
    if (C->h_ple_pin) cudaFreeHost(C->h_ple_pin);
    if (C->d_hc_normed) cudaFree(C->d_hc_normed);
    if (C->d_hc_low) cudaFree(C->d_hc_low);
    if (C->d_hc_up_out) cudaFree(C->d_hc_up_out);
    if (C->d_hc_inj_w) cudaFree(C->d_hc_inj_w);
    if (C->d_qsa_qk_buf) cudaFree(C->d_qsa_qk_buf);
    if (C->d_qsa_sel_idx) cudaFree(C->d_qsa_sel_idx);
    if (C->h_pipe_in) cudaFreeHost(C->h_pipe_in);
    if (C->h_pipe_out) cudaFreeHost(C->h_pipe_out);
    if (C->d_argmax) cudaFree(C->d_argmax);
    if (C->h_argmax_pin) cudaFreeHost(C->h_argmax_pin);
    if (C->d_x) cudaFree(C->d_x);
    if (C->d_u) cudaFree(C->d_u);
    if (C->d_qkv_buf) cudaFree(C->d_qkv_buf);
    if (C->d_conv_act) cudaFree(C->d_conv_act);
    if (C->d_z_buf) cudaFree(C->d_z_buf);
    if (C->d_seq_mid) cudaFree(C->d_seq_mid);
    if (C->d_seq_y) cudaFree(C->d_seq_y);
    if (C->d_branch_o) cudaFree(C->d_branch_o);
    if (C->d_g_val) cudaFree(C->d_g_val);
    if (C->d_beta_val) cudaFree(C->d_beta_val);
    if (C->d_k_buf) cudaFree(C->d_k_buf);
    if (C->d_v_buf) cudaFree(C->d_v_buf);
    if (C->d_lat_in) cudaFree(C->d_lat_in);
    if (C->d_pair_tok) cudaFree(C->d_pair_tok);
    if (C->d_pair_slot) cudaFree(C->d_pair_slot);
    if (C->d_moe_sorted_p) cudaFree(C->d_moe_sorted_p);
    if (C->d_moe_bkt_slot) cudaFree(C->d_moe_bkt_slot);
    if (C->d_moe_bkt_off) cudaFree(C->d_moe_bkt_off);
    if (C->d_moe_bkt_cnt) cudaFree(C->d_moe_bkt_cnt);
    if (C->d_moe_num_bkts) cudaFree(C->d_moe_num_bkts);
    if (C->p_sess_buf) {
        if (C->sess_buf_in_host) cudaFreeHost(C->p_sess_buf);
        else cudaFree(C->p_sess_buf);
    }
    if (C->d_pair_w) cudaFree(C->d_pair_w);
    if (C->d_moe_hid) cudaFree(C->d_moe_hid);
    if (C->d_eout) cudaFree(C->d_eout);
    if (C->d_moe_acc) cudaFree(C->d_moe_acc);
    if (C->d_moe_out) cudaFree(C->d_moe_out);
    if (C->d_sh_hid) cudaFree(C->d_sh_hid);
    if (C->d_sh_out) cudaFree(C->d_sh_out);
    if (C->d_attn_split) cudaFree(C->d_attn_split);
    if (C->d_logits) cudaFree(C->d_logits);
    if (C->d_xq) cudaFree(C->d_xq);
    if (C->d_zq) cudaFree(C->d_zq);
    if (C->d_xsc) cudaFree(C->d_xsc);
    if (C->d_zsc) cudaFree(C->d_zsc);
    free(C);
}

extern "C" void hg_engine_gpu_free(void *raw_ctx) {
    if (!raw_ctx) return;
    hg_engine_gpu_ctx_t *C = (hg_engine_gpu_ctx_t *)raw_ctx;
    if (C->n_stages > 1) {
        for (int s = 0; s < C->n_stages; s++) {
            if (C->stages[s]) hg_engine_gpu_free(C->stages[s]);
        }
        free(C);
        return;
    }
    int dev = C->dev;
    pthread_mutex_lock(&g_dev_mu[dev]);
    cudaSetDevice(dev);
    cudaStreamSynchronize(g_st[dev]);
    free_hg_engine_ctx_locked(C);
    pthread_mutex_unlock(&g_dev_mu[dev]);
}

extern "C" void hg_engine_gpu_reset(void *raw_ctx) {
    if (!raw_ctx) return;
    hg_engine_gpu_ctx_t *C = (hg_engine_gpu_ctx_t *)raw_ctx;
    if (C->n_stages > 1) {
        C->sess_kv_dirty = 1;
        for (int s = 0; s < C->n_stages; s++) {
            if (C->stages[s]) hg_engine_gpu_reset(C->stages[s]);
        }
        return;
    }
    int dev = C->dev;
    pthread_mutex_lock(&g_dev_mu[dev]);
    cudaSetDevice(dev);
    cudaStream_t st = g_st[dev];
    size_t n_clr_slots = C->multi_slot_dirty ? (size_t)C->max_slots : 1u;
    for (int l = 0; l < C->n_layers; l++) {
        dev_hg_layer_t *L = &C->layers[l];
        if (L->d_rec_state) cudaMemsetAsync(L->d_rec_state, 0, n_clr_slots * L->rec_elems_per_slot * sizeof(float), st);
        if (L->d_conv_hist) cudaMemsetAsync(L->d_conv_hist, 0, n_clr_slots * L->conv_elems_per_slot * sizeof(float), st);
        if (L->d_ple_conv_hist) cudaMemsetAsync(L->d_ple_conv_hist, 0, n_clr_slots * L->ple_hist_elems_per_slot * sizeof(float), st);
        if (L->d_qsa_tail) cudaMemsetAsync(L->d_qsa_tail, 0, n_clr_slots * L->qsa_compress_ratio * L->qsa_head_dim * sizeof(float), st);
    }
    C->multi_slot_dirty = 0;
    C->sess_kv_dirty = 1;
    C->has_pending_sample = 0;
    C->n_soft_in = 0;
    C->h_mrope_user_len = 0;
    if (C->d_slot_rope_delta) {
        cudaMemsetAsync(C->d_slot_rope_delta, 0, (size_t)C->max_slots * sizeof(int), st);
    }
    C->next_sample.temperature = 0.0f;
    C->next_sample.top_p       = 1.0f;
    C->next_sample.rng_seed    = 0ULL;
    if (C->mtp.present) {
        C->mtp.valid_len    = 0;
        C->mtp.pending_cnt  = 0;
        C->mtp.pending_tok0 = 0;
        if (C->mtp.layer.d_qsa_tail) {
            cudaMemsetAsync(
                C->mtp.layer.d_qsa_tail, 0,
                (size_t)C->mtp.layer.qsa_compress_ratio * C->mtp.layer.qsa_head_dim * sizeof(float), st
            );
        }
    }
    cudaStreamSynchronize(st);
    pthread_mutex_unlock(&g_dev_mu[dev]);
}

extern "C" int hg_engine_gpu_save_prefix(void *raw_ctx, int prefix_len) {
    if (!raw_ctx || prefix_len <= 0) return 0;
    hg_engine_gpu_ctx_t *C = (hg_engine_gpu_ctx_t *)raw_ctx;
    if (C->n_stages > 1) {
        for (int s = 0; s < C->n_stages; s++) {
            if (C->stages[s] && !hg_engine_gpu_save_prefix(C->stages[s], prefix_len)) return 0;
        }
        C->snap_len = prefix_len;
        return 1;
    }
    if (prefix_len > C->max_seq) return 0;
    int dev = C->dev;
    pthread_mutex_lock(&g_dev_mu[dev]);
    cudaSetDevice(dev);
    cudaStream_t st = g_st[dev];

    int need_cap = prefix_len > C->snap_kv_cap ? ((prefix_len + 1023) & ~1023) : C->snap_kv_cap;
    if (need_cap > C->max_seq) need_cap = C->max_seq;
    int realloc_kv = (need_cap > C->snap_kv_cap) ? 1 : 0;

    /* Preserve >= 96 MiB free VRAM headroom so co-resident vision_encoder (:8794 on GPU 2) never OOMs */
    size_t add_b = 0u;
    for (int l = 0; l < C->n_layers; l++) {
        dev_hg_layer_t *L = &C->layers[l];
        if (L->d_rec_state && !L->d_snap_rec) add_b += L->rec_elems_per_slot * sizeof(float);
        if (L->d_conv_hist && !L->d_snap_conv) add_b += L->conv_elems_per_slot * sizeof(float);
        if (L->d_ple_conv_hist && !L->d_snap_ple) add_b += L->ple_hist_elems_per_slot * sizeof(float);
        if (L->seq_kind == HG_SEQ_GQA && L->d_k_cache && L->d_v_cache && (realloc_kv || !L->d_snap_k)) {
            int delta_cap = L->d_snap_k ? (need_cap - C->snap_kv_cap) : need_cap;
            if (delta_cap > 0) add_b += 2u * (size_t)delta_cap * L->n_kv_heads * L->head_dim * sizeof(uint16_t);
        }
    }
    if (add_b > 0u) {
        size_t free_b = 0u, tot_mem = 0u;
        if (cudaMemGetInfo(&free_b, &tot_mem) == cudaSuccess && free_b < add_b + (96ULL << 20)) {
            pthread_mutex_unlock(&g_dev_mu[dev]);
            return 0;
        }
    }

    for (int l = 0; l < C->n_layers; l++) {
        dev_hg_layer_t *L = &C->layers[l];
        if (L->d_rec_state) {
            size_t nb = L->rec_elems_per_slot * sizeof(float);
            if (!L->d_snap_rec && cudaMalloc(&L->d_snap_rec, nb) != cudaSuccess) {
                cudaGetLastError(); pthread_mutex_unlock(&g_dev_mu[dev]); return 0;
            }
            cudaMemcpyAsync(L->d_snap_rec, L->d_rec_state, nb, cudaMemcpyDeviceToDevice, st);
        }
        if (L->d_conv_hist) {
            size_t nb = L->conv_elems_per_slot * sizeof(float);
            if (!L->d_snap_conv && cudaMalloc(&L->d_snap_conv, nb) != cudaSuccess) {
                cudaGetLastError(); pthread_mutex_unlock(&g_dev_mu[dev]); return 0;
            }
            cudaMemcpyAsync(L->d_snap_conv, L->d_conv_hist, nb, cudaMemcpyDeviceToDevice, st);
        }
        if (L->d_ple_conv_hist) {
            size_t nb = L->ple_hist_elems_per_slot * sizeof(float);
            if (!L->d_snap_ple && cudaMalloc(&L->d_snap_ple, nb) != cudaSuccess) {
                cudaGetLastError(); pthread_mutex_unlock(&g_dev_mu[dev]); return 0;
            }
            cudaMemcpyAsync(L->d_snap_ple, L->d_ple_conv_hist, nb, cudaMemcpyDeviceToDevice, st);
        }
        if (L->seq_kind == HG_SEQ_GQA && L->d_k_cache && L->d_v_cache) {
            size_t kv_dim = (size_t)L->n_kv_heads * L->head_dim;
            if (realloc_kv || !L->d_snap_k || !L->d_snap_v) {
                if (L->d_snap_k) { cudaFree(L->d_snap_k); L->d_snap_k = NULL; }
                if (L->d_snap_v) { cudaFree(L->d_snap_v); L->d_snap_v = NULL; }
                size_t cap_b = (size_t)need_cap * kv_dim * sizeof(uint16_t);
                if (cudaMalloc(&L->d_snap_k, cap_b) != cudaSuccess ||
                    cudaMalloc(&L->d_snap_v, cap_b) != cudaSuccess) {
                    cudaGetLastError(); pthread_mutex_unlock(&g_dev_mu[dev]); return 0;
                }
            }
            size_t copy_b = (size_t)prefix_len * kv_dim * sizeof(uint16_t);
            cudaMemcpyAsync(L->d_snap_k, L->d_k_cache, copy_b, cudaMemcpyDeviceToDevice, st);
            cudaMemcpyAsync(L->d_snap_v, L->d_v_cache, copy_b, cudaMemcpyDeviceToDevice, st);
        }
        if (L->has_qsa_indexer && L->d_qsa_tail && L->d_qsa_k_comp) {
            size_t tail_b = (size_t)L->qsa_compress_ratio * L->qsa_head_dim * sizeof(float);
            if (!L->d_snap_qsa_tail && cudaMalloc(&L->d_snap_qsa_tail, tail_b) != cudaSuccess) {
                cudaGetLastError(); pthread_mutex_unlock(&g_dev_mu[dev]); return 0;
            }
            cudaMemcpyAsync(L->d_snap_qsa_tail, L->d_qsa_tail, tail_b, cudaMemcpyDeviceToDevice, st);
            uint32_t cr = L->qsa_compress_ratio > 0u ? L->qsa_compress_ratio : 4u;
            size_t cap_g = ((size_t)need_cap + cr - 1u) / cr;
            if (realloc_kv || !L->d_snap_qsa_comp) {
                if (L->d_snap_qsa_comp) { cudaFree(L->d_snap_qsa_comp); L->d_snap_qsa_comp = NULL; }
                if (cudaMalloc(&L->d_snap_qsa_comp, cap_g * L->qsa_head_dim * sizeof(uint16_t)) != cudaSuccess) {
                    cudaGetLastError(); pthread_mutex_unlock(&g_dev_mu[dev]); return 0;
                }
            }
            size_t copy_g = ((size_t)prefix_len + cr - 1u) / cr;
            cudaMemcpyAsync(L->d_snap_qsa_comp, L->d_qsa_k_comp, copy_g * L->qsa_head_dim * sizeof(uint16_t), cudaMemcpyDeviceToDevice, st);
        }
    }
    if (C->mtp.present && C->mtp.valid_len >= 0) {
        dev_hg_layer_t *ML = &C->mtp.layer;
        uint32_t hc_mult = (C->hc_count > 1u) ? C->hc_count : 1u;
        size_t hc_D = (size_t)hc_mult * C->d_model;
        if (!C->mtp.d_snap_prev_x_hc &&
            cudaMalloc(&C->mtp.d_snap_prev_x_hc, 2u * hc_D * sizeof(float)) != cudaSuccess) {
            cudaGetLastError(); pthread_mutex_unlock(&g_dev_mu[dev]); return 0;
        }
        cudaMemcpyAsync(C->mtp.d_snap_prev_x_hc, C->mtp.d_prev_x_hc, 2u * hc_D * sizeof(float), cudaMemcpyDeviceToDevice, st);
        int mv = C->mtp.valid_len;
        if (ML->seq_kind == HG_SEQ_GQA && ML->d_k_cache && ML->d_v_cache) {
            size_t kv_dim = (size_t)ML->n_kv_heads * ML->head_dim;
            if (realloc_kv || !ML->d_snap_k || !ML->d_snap_v) {
                if (ML->d_snap_k) { cudaFree(ML->d_snap_k); ML->d_snap_k = NULL; }
                if (ML->d_snap_v) { cudaFree(ML->d_snap_v); ML->d_snap_v = NULL; }
                size_t cap_b = (size_t)need_cap * kv_dim * sizeof(uint16_t);
                if (cudaMalloc(&ML->d_snap_k, cap_b) != cudaSuccess ||
                    cudaMalloc(&ML->d_snap_v, cap_b) != cudaSuccess) {
                    cudaGetLastError(); pthread_mutex_unlock(&g_dev_mu[dev]); return 0;
                }
            }
            if (mv > 0) {
                size_t copy_b = (size_t)mv * kv_dim * sizeof(uint16_t);
                cudaMemcpyAsync(ML->d_snap_k, ML->d_k_cache, copy_b, cudaMemcpyDeviceToDevice, st);
                cudaMemcpyAsync(ML->d_snap_v, ML->d_v_cache, copy_b, cudaMemcpyDeviceToDevice, st);
            }
        }
        if (ML->has_qsa_indexer && ML->d_qsa_tail && ML->d_qsa_k_comp) {
            size_t tail_b = (size_t)ML->qsa_compress_ratio * ML->qsa_head_dim * sizeof(float);
            if (!ML->d_snap_qsa_tail && cudaMalloc(&ML->d_snap_qsa_tail, tail_b) != cudaSuccess) {
                cudaGetLastError(); pthread_mutex_unlock(&g_dev_mu[dev]); return 0;
            }
            cudaMemcpyAsync(ML->d_snap_qsa_tail, ML->d_qsa_tail, tail_b, cudaMemcpyDeviceToDevice, st);
            uint32_t cr = ML->qsa_compress_ratio > 0u ? ML->qsa_compress_ratio : 4u;
            size_t cap_g = ((size_t)need_cap + cr - 1u) / cr;
            if (realloc_kv || !ML->d_snap_qsa_comp) {
                if (ML->d_snap_qsa_comp) { cudaFree(ML->d_snap_qsa_comp); ML->d_snap_qsa_comp = NULL; }
                if (cudaMalloc(&ML->d_snap_qsa_comp, cap_g * ML->qsa_head_dim * sizeof(uint16_t)) != cudaSuccess) {
                    cudaGetLastError(); pthread_mutex_unlock(&g_dev_mu[dev]); return 0;
                }
            }
            size_t copy_g = ((size_t)mv + cr - 1u) / cr;
            if (copy_g > 0) {
                cudaMemcpyAsync(ML->d_snap_qsa_comp, ML->d_qsa_k_comp, copy_g * ML->qsa_head_dim * sizeof(uint16_t), cudaMemcpyDeviceToDevice, st);
            }
        }
        C->mtp.snap_valid_len    = C->mtp.valid_len;
        C->mtp.snap_pending_cnt  = C->mtp.pending_cnt;
        C->mtp.snap_pending_tok0 = C->mtp.pending_tok0;
    }
    if (cudaStreamSynchronize(st) != cudaSuccess) {
        cudaGetLastError();
        pthread_mutex_unlock(&g_dev_mu[dev]);
        return 0;
    }
    C->snap_kv_cap = need_cap;
    C->snap_len = prefix_len;
    C->snap_rope_delta = 0;
    if (C->d_slot_rope_delta) {
        cudaMemcpy(&C->snap_rope_delta, C->d_slot_rope_delta, sizeof(int), cudaMemcpyDeviceToHost);
    }
    pthread_mutex_unlock(&g_dev_mu[dev]);
    return 1;
}

extern "C" int hg_engine_gpu_restore_prefix(void *raw_ctx, int prefix_len) {
    if (!raw_ctx || prefix_len <= 0) return 0;
    hg_engine_gpu_ctx_t *C = (hg_engine_gpu_ctx_t *)raw_ctx;
    if (C->n_stages > 1) {
        if (C->snap_len != prefix_len) return 0;
        if (C->sess_snap_len > 0 && prefix_len <= C->sess_snap_len) C->sess_kv_dirty = 1;
        for (int s = 0; s < C->n_stages; s++) {
            if (C->stages[s] && !hg_engine_gpu_restore_prefix(C->stages[s], prefix_len)) return 0;
        }
        return 1;
    }
    int dev = C->dev;
    pthread_mutex_lock(&g_dev_mu[dev]);
    if (C->snap_len != prefix_len) {
        pthread_mutex_unlock(&g_dev_mu[dev]);
        return 0;
    }
    if (C->sess_snap_len > 0 && (prefix_len <= C->sess_snap_len || C->multi_slot_dirty)) {
        C->sess_kv_dirty = 1;
    }
    cudaSetDevice(dev);
    cudaStream_t st = g_st[dev];
    C->h_mrope_user_len = 0;
    if (C->d_slot_rope_delta) {
        cudaMemcpyAsync(C->d_slot_rope_delta, &C->snap_rope_delta, sizeof(int), cudaMemcpyHostToDevice, st);
    }
    for (int l = 0; l < C->n_layers; l++) {
        dev_hg_layer_t *L = &C->layers[l];
        if (L->d_rec_state && L->d_snap_rec) {
            cudaMemcpyAsync(L->d_rec_state, L->d_snap_rec, L->rec_elems_per_slot * sizeof(float), cudaMemcpyDeviceToDevice, st);
        }
        if (L->d_conv_hist && L->d_snap_conv) {
            cudaMemcpyAsync(L->d_conv_hist, L->d_snap_conv, L->conv_elems_per_slot * sizeof(float), cudaMemcpyDeviceToDevice, st);
        }
        if (L->d_ple_conv_hist && L->d_snap_ple) {
            cudaMemcpyAsync(L->d_ple_conv_hist, L->d_snap_ple, L->ple_hist_elems_per_slot * sizeof(float), cudaMemcpyDeviceToDevice, st);
        }
        /* Only restore KV/QSA slot-0 prefix if a multi-slot batch could have overwritten slot 0 */
        if (C->multi_slot_dirty && L->seq_kind == HG_SEQ_GQA && L->d_k_cache && L->d_snap_k) {
            size_t copy_b = (size_t)prefix_len * (size_t)L->n_kv_heads * L->head_dim * sizeof(uint16_t);
            cudaMemcpyAsync(L->d_k_cache, L->d_snap_k, copy_b, cudaMemcpyDeviceToDevice, st);
            cudaMemcpyAsync(L->d_v_cache, L->d_snap_v, copy_b, cudaMemcpyDeviceToDevice, st);
        }
        if (L->has_qsa_indexer && L->d_qsa_tail && L->d_snap_qsa_tail) {
            size_t tail_b = (size_t)L->qsa_compress_ratio * L->qsa_head_dim * sizeof(float);
            cudaMemcpyAsync(L->d_qsa_tail, L->d_snap_qsa_tail, tail_b, cudaMemcpyDeviceToDevice, st);
            uint32_t cr = L->qsa_compress_ratio > 0u ? L->qsa_compress_ratio : 4u;
            size_t copy_g = ((size_t)prefix_len + cr - 1u) / cr;
            if (C->multi_slot_dirty && L->d_snap_qsa_comp) {
                cudaMemcpyAsync(L->d_qsa_k_comp, L->d_snap_qsa_comp, copy_g * L->qsa_head_dim * sizeof(uint16_t), cudaMemcpyDeviceToDevice, st);
            } else if (copy_g > 0 && L->d_snap_qsa_comp) {
                /* Always restore boundary group in case partial tail completed it */
                size_t bg = copy_g - 1u;
                size_t g_b = (size_t)L->qsa_head_dim * sizeof(uint16_t);
                cudaMemcpyAsync(L->d_qsa_k_comp + bg * L->qsa_head_dim, L->d_snap_qsa_comp + bg * L->qsa_head_dim, g_b, cudaMemcpyDeviceToDevice, st);
            }
        }
    }
    if (C->mtp.present && C->mtp.d_snap_prev_x_hc) {
        dev_hg_layer_t *ML = &C->mtp.layer;
        uint32_t hc_mult = (C->hc_count > 1u) ? C->hc_count : 1u;
        size_t hc_D = (size_t)hc_mult * C->d_model;
        cudaMemcpyAsync(C->mtp.d_prev_x_hc, C->mtp.d_snap_prev_x_hc, 2u * hc_D * sizeof(float), cudaMemcpyDeviceToDevice, st);
        int mv = C->mtp.snap_valid_len;
        if (C->multi_slot_dirty && mv > 0 && ML->seq_kind == HG_SEQ_GQA && ML->d_k_cache && ML->d_snap_k) {
            size_t copy_b = (size_t)mv * (size_t)ML->n_kv_heads * ML->head_dim * sizeof(uint16_t);
            cudaMemcpyAsync(ML->d_k_cache, ML->d_snap_k, copy_b, cudaMemcpyDeviceToDevice, st);
            cudaMemcpyAsync(ML->d_v_cache, ML->d_snap_v, copy_b, cudaMemcpyDeviceToDevice, st);
        }
        if (ML->has_qsa_indexer && ML->d_qsa_tail && ML->d_snap_qsa_tail) {
            size_t tail_b = (size_t)ML->qsa_compress_ratio * ML->qsa_head_dim * sizeof(float);
            cudaMemcpyAsync(ML->d_qsa_tail, ML->d_snap_qsa_tail, tail_b, cudaMemcpyDeviceToDevice, st);
            uint32_t cr = ML->qsa_compress_ratio > 0u ? ML->qsa_compress_ratio : 4u;
            size_t copy_g = mv > 0 ? (((size_t)mv + cr - 1u) / cr) : 0u;
            if (C->multi_slot_dirty && copy_g > 0 && ML->d_snap_qsa_comp) {
                cudaMemcpyAsync(ML->d_qsa_k_comp, ML->d_snap_qsa_comp, copy_g * ML->qsa_head_dim * sizeof(uint16_t), cudaMemcpyDeviceToDevice, st);
            } else if (copy_g > 0 && ML->d_snap_qsa_comp) {
                size_t bg = copy_g - 1u;
                size_t g_b = (size_t)ML->qsa_head_dim * sizeof(uint16_t);
                cudaMemcpyAsync(ML->d_qsa_k_comp + bg * ML->qsa_head_dim, ML->d_snap_qsa_comp + bg * ML->qsa_head_dim, g_b, cudaMemcpyDeviceToDevice, st);
            }
        }
        C->mtp.valid_len    = C->mtp.snap_valid_len;
        C->mtp.pending_cnt  = C->mtp.snap_pending_cnt;
        C->mtp.pending_tok0 = C->mtp.snap_pending_tok0;
    }
    if (cudaStreamSynchronize(st) != cudaSuccess) {
        cudaGetLastError();
        pthread_mutex_unlock(&g_dev_mu[dev]);
        return 0;
    }
    pthread_mutex_unlock(&g_dev_mu[dev]);
    return 1;
}

static size_t hg_calc_session_snap_bytes(const hg_engine_gpu_ctx_t *C) {
    size_t tot = 0u;
    for (int l = 0; l < C->n_layers; l++) {
        const dev_hg_layer_t *L = &C->layers[l];
        if (L->d_rec_state)     tot += (L->rec_elems_per_slot * sizeof(float) + 255u) & ~255u;
        if (L->d_conv_hist)     tot += (L->conv_elems_per_slot * sizeof(float) + 255u) & ~255u;
        if (L->d_ple_conv_hist) tot += (L->ple_hist_elems_per_slot * sizeof(float) + 255u) & ~255u;
        if (L->has_qsa_indexer && L->d_qsa_tail && L->d_qsa_k_comp) {
            tot += ((size_t)L->qsa_compress_ratio * L->qsa_head_dim * sizeof(float) + 255u) & ~255u;
            tot += ((size_t)L->qsa_head_dim * sizeof(uint16_t) + 255u) & ~255u;
        }
    }
    if (C->mtp.present) {
        uint32_t hc_mult = (C->hc_count > 1u) ? C->hc_count : 1u;
        size_t hc_D = (size_t)hc_mult * C->d_model;
        tot += (2u * hc_D * sizeof(float) + 255u) & ~255u;
        const dev_hg_layer_t *ML = &C->mtp.layer;
        if (ML->has_qsa_indexer && ML->d_qsa_tail && ML->d_qsa_k_comp) {
            tot += ((size_t)ML->qsa_compress_ratio * ML->qsa_head_dim * sizeof(float) + 255u) & ~255u;
            tot += ((size_t)ML->qsa_head_dim * sizeof(uint16_t) + 255u) & ~255u;
        }
    }
    return tot;
}

extern "C" int hg_engine_gpu_save_session(void *raw_ctx, int session_len) {
    if (!raw_ctx || session_len <= 0) return 0;
    hg_engine_gpu_ctx_t *C = (hg_engine_gpu_ctx_t *)raw_ctx;
    if (C->n_stages > 1) {
        C->sess_snap_len = 0;
        C->sess_kv_dirty = 1;
        for (int s = 0; s < C->n_stages; s++) {
            if (C->stages[s] && !hg_engine_gpu_save_session(C->stages[s], session_len)) return 0;
        }
        C->sess_snap_len = session_len;
        C->sess_kv_dirty = 0;
        return 1;
    }
    if (session_len > C->max_seq) return 0;
    int dev = C->dev;
    pthread_mutex_lock(&g_dev_mu[dev]);
    C->sess_snap_len = 0;
    C->sess_kv_dirty = 1;
    cudaSetDevice(dev);
    cudaStream_t st = g_st[dev];

    size_t need_b = hg_calc_session_snap_bytes(C);
    if (need_b == 0u) {
        pthread_mutex_unlock(&g_dev_mu[dev]);
        return 0;
    }
    if (!C->p_sess_buf || C->sess_buf_bytes < need_b) {
        if (C->p_sess_buf) {
            if (C->sess_buf_in_host) cudaFreeHost(C->p_sess_buf);
            else cudaFree(C->p_sess_buf);
            C->p_sess_buf = NULL;
            C->sess_buf_bytes = 0u;
        }
        size_t free_b = 0u, tot_mem = 0u;
        cudaMemGetInfo(&free_b, &tot_mem);
        if (free_b >= need_b + (256ULL << 20) && cudaMalloc(&C->p_sess_buf, need_b) == cudaSuccess) {
            C->sess_buf_in_host = 0;
            C->sess_buf_bytes = need_b;
        } else {
            cudaGetLastError();
            if (cudaHostAlloc(&C->p_sess_buf, need_b, cudaHostAllocDefault) != cudaSuccess) {
                cudaGetLastError();
                pthread_mutex_unlock(&g_dev_mu[dev]);
                return 0;
            }
            C->sess_buf_in_host = 1;
            C->sess_buf_bytes = need_b;
        }
    }

    uint8_t *dst = (uint8_t *)C->p_sess_buf;
    size_t off = 0u;
    for (int l = 0; l < C->n_layers; l++) {
        dev_hg_layer_t *L = &C->layers[l];
        if (L->d_rec_state) {
            size_t nb = L->rec_elems_per_slot * sizeof(float);
            cudaMemcpyAsync(dst + off, L->d_rec_state, nb, cudaMemcpyDefault, st);
            off += (nb + 255u) & ~255u;
        }
        if (L->d_conv_hist) {
            size_t nb = L->conv_elems_per_slot * sizeof(float);
            cudaMemcpyAsync(dst + off, L->d_conv_hist, nb, cudaMemcpyDefault, st);
            off += (nb + 255u) & ~255u;
        }
        if (L->d_ple_conv_hist) {
            size_t nb = L->ple_hist_elems_per_slot * sizeof(float);
            cudaMemcpyAsync(dst + off, L->d_ple_conv_hist, nb, cudaMemcpyDefault, st);
            off += (nb + 255u) & ~255u;
        }
        if (L->has_qsa_indexer && L->d_qsa_tail && L->d_qsa_k_comp) {
            size_t tail_b = (size_t)L->qsa_compress_ratio * L->qsa_head_dim * sizeof(float);
            cudaMemcpyAsync(dst + off, L->d_qsa_tail, tail_b, cudaMemcpyDefault, st);
            off += (tail_b + 255u) & ~255u;
            uint32_t cr = L->qsa_compress_ratio > 0u ? L->qsa_compress_ratio : 4u;
            size_t copy_g = ((size_t)session_len + cr - 1u) / cr;
            size_t g_b = (size_t)L->qsa_head_dim * sizeof(uint16_t);
            if (copy_g > 0u) {
                size_t bg = copy_g - 1u;
                cudaMemcpyAsync(dst + off, L->d_qsa_k_comp + bg * L->qsa_head_dim, g_b, cudaMemcpyDefault, st);
            }
            off += (g_b + 255u) & ~255u;
        }
    }
    if (C->mtp.present) {
        uint32_t hc_mult = (C->hc_count > 1u) ? C->hc_count : 1u;
        size_t hc_D = (size_t)hc_mult * C->d_model;
        size_t prev_b = 2u * hc_D * sizeof(float);
        if (C->mtp.d_prev_x_hc) {
            cudaMemcpyAsync(dst + off, C->mtp.d_prev_x_hc, prev_b, cudaMemcpyDefault, st);
        }
        off += (prev_b + 255u) & ~255u;
        dev_hg_layer_t *ML = &C->mtp.layer;
        if (ML->has_qsa_indexer && ML->d_qsa_tail && ML->d_qsa_k_comp) {
            size_t tail_b = (size_t)ML->qsa_compress_ratio * ML->qsa_head_dim * sizeof(float);
            cudaMemcpyAsync(dst + off, ML->d_qsa_tail, tail_b, cudaMemcpyDefault, st);
            off += (tail_b + 255u) & ~255u;
            uint32_t cr = ML->qsa_compress_ratio > 0u ? ML->qsa_compress_ratio : 4u;
            int mv = C->mtp.valid_len;
            size_t copy_g = mv > 0 ? (((size_t)mv + cr - 1u) / cr) : 0u;
            size_t g_b = (size_t)ML->qsa_head_dim * sizeof(uint16_t);
            if (copy_g > 0u) {
                size_t bg = copy_g - 1u;
                cudaMemcpyAsync(dst + off, ML->d_qsa_k_comp + bg * ML->qsa_head_dim, g_b, cudaMemcpyDefault, st);
            }
            off += (g_b + 255u) & ~255u;
        }
        C->mtp.sess_valid_len    = C->mtp.valid_len;
        C->mtp.sess_pending_cnt  = C->mtp.pending_cnt;
        C->mtp.sess_pending_tok0 = C->mtp.pending_tok0;
    }
    C->sess_rope_delta = 0;
    if (C->d_slot_rope_delta) {
        cudaMemcpyAsync(&C->sess_rope_delta, C->d_slot_rope_delta, sizeof(int), cudaMemcpyDeviceToHost, st);
    }
    if (cudaStreamSynchronize(st) != cudaSuccess) {
        cudaGetLastError();
        pthread_mutex_unlock(&g_dev_mu[dev]);
        return 0;
    }
    C->sess_snap_len = session_len;
    C->sess_kv_dirty = 0;
    pthread_mutex_unlock(&g_dev_mu[dev]);
    return 1;
}

extern "C" int hg_engine_gpu_restore_session(void *raw_ctx, int session_len) {
    if (!raw_ctx || session_len <= 0) return 0;
    hg_engine_gpu_ctx_t *C = (hg_engine_gpu_ctx_t *)raw_ctx;
    if (C->n_stages > 1) {
        if (C->sess_snap_len != session_len || C->sess_kv_dirty) return 0;
        for (int s = 0; s < C->n_stages; s++) {
            if (C->stages[s] && !hg_engine_gpu_restore_session(C->stages[s], session_len)) {
                C->sess_kv_dirty = 1;
                return 0;
            }
        }
        return 1;
    }
    int dev = C->dev;
    pthread_mutex_lock(&g_dev_mu[dev]);
    if (!C->p_sess_buf || C->sess_snap_len != session_len || C->sess_kv_dirty) {
        pthread_mutex_unlock(&g_dev_mu[dev]);
        return 0;
    }
    cudaSetDevice(dev);
    cudaStream_t st = g_st[dev];
    C->h_mrope_user_len = 0;
    if (C->d_slot_rope_delta) {
        cudaMemcpyAsync(C->d_slot_rope_delta, &C->sess_rope_delta, sizeof(int), cudaMemcpyHostToDevice, st);
    }

    const uint8_t *src = (const uint8_t *)C->p_sess_buf;
    size_t off = 0u;
    for (int l = 0; l < C->n_layers; l++) {
        dev_hg_layer_t *L = &C->layers[l];
        if (L->d_rec_state) {
            size_t nb = L->rec_elems_per_slot * sizeof(float);
            cudaMemcpyAsync(L->d_rec_state, src + off, nb, cudaMemcpyDefault, st);
            off += (nb + 255u) & ~255u;
        }
        if (L->d_conv_hist) {
            size_t nb = L->conv_elems_per_slot * sizeof(float);
            cudaMemcpyAsync(L->d_conv_hist, src + off, nb, cudaMemcpyDefault, st);
            off += (nb + 255u) & ~255u;
        }
        if (L->d_ple_conv_hist) {
            size_t nb = L->ple_hist_elems_per_slot * sizeof(float);
            cudaMemcpyAsync(L->d_ple_conv_hist, src + off, nb, cudaMemcpyDefault, st);
            off += (nb + 255u) & ~255u;
        }
        if (L->has_qsa_indexer && L->d_qsa_tail && L->d_qsa_k_comp) {
            size_t tail_b = (size_t)L->qsa_compress_ratio * L->qsa_head_dim * sizeof(float);
            cudaMemcpyAsync(L->d_qsa_tail, src + off, tail_b, cudaMemcpyDefault, st);
            off += (tail_b + 255u) & ~255u;
            uint32_t cr = L->qsa_compress_ratio > 0u ? L->qsa_compress_ratio : 4u;
            size_t copy_g = ((size_t)session_len + cr - 1u) / cr;
            size_t g_b = (size_t)L->qsa_head_dim * sizeof(uint16_t);
            if (copy_g > 0u) {
                size_t bg = copy_g - 1u;
                cudaMemcpyAsync(L->d_qsa_k_comp + bg * L->qsa_head_dim, src + off, g_b, cudaMemcpyDefault, st);
            }
            off += (g_b + 255u) & ~255u;
        }
    }
    if (C->mtp.present) {
        uint32_t hc_mult = (C->hc_count > 1u) ? C->hc_count : 1u;
        size_t hc_D = (size_t)hc_mult * C->d_model;
        size_t prev_b = 2u * hc_D * sizeof(float);
        if (C->mtp.d_prev_x_hc) {
            cudaMemcpyAsync(C->mtp.d_prev_x_hc, src + off, prev_b, cudaMemcpyDefault, st);
        }
        off += (prev_b + 255u) & ~255u;
        dev_hg_layer_t *ML = &C->mtp.layer;
        if (ML->has_qsa_indexer && ML->d_qsa_tail && ML->d_qsa_k_comp) {
            size_t tail_b = (size_t)ML->qsa_compress_ratio * ML->qsa_head_dim * sizeof(float);
            cudaMemcpyAsync(ML->d_qsa_tail, src + off, tail_b, cudaMemcpyDefault, st);
            off += (tail_b + 255u) & ~255u;
            uint32_t cr = ML->qsa_compress_ratio > 0u ? ML->qsa_compress_ratio : 4u;
            int mv = C->mtp.sess_valid_len;
            size_t copy_g = mv > 0 ? (((size_t)mv + cr - 1u) / cr) : 0u;
            size_t g_b = (size_t)ML->qsa_head_dim * sizeof(uint16_t);
            if (copy_g > 0u) {
                size_t bg = copy_g - 1u;
                cudaMemcpyAsync(ML->d_qsa_k_comp + bg * ML->qsa_head_dim, src + off, g_b, cudaMemcpyDefault, st);
            }
            off += (g_b + 255u) & ~255u;
        }
        C->mtp.valid_len    = C->mtp.sess_valid_len;
        C->mtp.pending_cnt  = C->mtp.sess_pending_cnt;
        C->mtp.pending_tok0 = C->mtp.sess_pending_tok0;
    }
    if (cudaStreamSynchronize(st) != cudaSuccess) {
        cudaGetLastError();
        pthread_mutex_unlock(&g_dev_mu[dev]);
        return 0;
    }
    pthread_mutex_unlock(&g_dev_mu[dev]);
    return 1;
}

static hg_engine_gpu_ctx_t *hg_engine_gpu_init_dev(
    const hg_model_desc_t *desc, int dev, int l_lo, int l_hi, int has_emb, int has_head
) {
    int n_sub = l_hi - l_lo;
    if (n_sub <= 0) return NULL;
    hg_engine_gpu_ctx_t *C = (hg_engine_gpu_ctx_t *)calloc(1, sizeof(hg_engine_gpu_ctx_t));
    if (!C) return NULL;

    pthread_mutex_lock(&g_dev_mu[dev]);
    cudaSetDevice(dev);
    C->dev      = dev;
    C->has_emb  = has_emb;
    C->has_head = has_head;
    C->n_stages = 1;
    C->n_layers   = n_sub;
    C->max_seq    = desc->max_seq > 0 ? desc->max_seq : 16384;
    C->max_slots  = desc->max_slots > 0 ? desc->max_slots : 16;
    C->d_model       = desc->d_model;
    C->vocab_size    = desc->vocab_size;
    C->hc_count      = desc->hc_count;
    C->hc_lowrank    = desc->hc_lowrank;
    C->ple_lookup_cb = desc->ple_lookup_cb;
    C->ple_user_ctx  = desc->ple_user_ctx;
    C->rms_eps       = desc->rms_eps > 0.0f ? desc->rms_eps : 1e-6f;
    C->bf16_round    = desc->bf16_round;
    C->max_k         = (desc->hc_count > 1u) ? (desc->hc_count * desc->d_model) : desc->d_model;
    const char *cg_env = getenv("CLOVER_DISABLE_CUDA_GRAPH");
    C->use_cuda_graphs = (cg_env && strcmp(cg_env, "1") == 0) ? 0 : 1;

    uint32_t D = desc->d_model;
    uint32_t hc_mult = (desc->hc_count > 1u) ? desc->hc_count : 1u;
    size_t hc_D = (size_t)hc_mult * D;
    if (!upload_f32_1d(desc->inv_freq, desc->inv_freq_len, &C->d_inv_freq) ||
        (has_emb && !upload_hg_dev_mat(C, &desc->emb_mat, &C->emb_mat)) ||
        (has_head && !upload_hg_dev_mat(C, &desc->lm_mat, &C->lm_mat)) ||
        (has_head && desc->hc_count <= 1u && !upload_f32_1d(desc->norm_w, D, &C->d_norm_w)) ||
        (has_head && desc->hc_count > 1u && (
            !upload_f32_1d(desc->final_hc_norm, hc_D, &C->d_final_hc_norm) ||
            !upload_hg_dev_mat(C, &desc->final_hc_dn, &C->final_hc_dn) ||
            !upload_hg_dev_mat(C, &desc->final_hc_up, &C->final_hc_up)))) {
        free_hg_engine_ctx_locked(C);
        pthread_mutex_unlock(&g_dev_mu[dev]);
        return NULL;
    }

    if (has_head && D <= 4096u) {
        const char *clv_bin = getenv("CLOVER_CONSCIENCE_LORA_BIN");
        if (clv_bin && clv_bin[0]) {
            FILE *cfp = fopen(clv_bin, "rb");
            if (cfp) {
                uint32_t hdr[3] = {0, 0, 0};
                float raw_gate = 0.0f;
                if (fread(hdr, sizeof(uint32_t), 3, cfp) == 3 &&
                    fread(&raw_gate, sizeof(float), 1, cfp) == 1 &&
                    hdr[0] == 0x434C5631u && hdr[1] == D && hdr[2] >= 1u && hdr[2] <= 64u) {
                    uint32_t rk = hdr[2];
                    size_t n_floats = (size_t)2u * D + (size_t)2u * rk * D;
                    float *h_buf = (float *)malloc(n_floats * sizeof(float));
                    if (h_buf && fread(h_buf, sizeof(float), n_floats, cfp) == n_floats) {
                        const float *p_lnw = h_buf;
                        const float *p_lnb = p_lnw + D;
                        const float *p_a   = p_lnb + D;
                        const float *p_b   = p_a + (size_t)rk * D;
                        if (upload_f32_1d(p_lnw, D, &C->d_conscience_ln_w) &&
                            upload_f32_1d(p_lnb, D, &C->d_conscience_ln_b) &&
                            upload_f32_1d(p_a, (size_t)rk * D, &C->d_conscience_a) &&
                            upload_f32_1d(p_b, (size_t)D * rk, &C->d_conscience_b)) {
                            C->conscience_rank     = (int)rk;
                            C->conscience_scale    = tanhf(raw_gate);
                            C->has_conscience_lora = 1;
                            fprintf(stderr,
                                "[hg-cuda] Mounted AGENTS.md Conscience Residual LoRA (gpu=%d, d=%u, rank=%u, scale=%.5f) from %s\n",
                                dev, D, rk, C->conscience_scale, clv_bin);
                        }
                    }
                    if (h_buf) free(h_buf);
                }
                fclose(cfp);
            }
        }
    }

    C->layers = (dev_hg_layer_t *)calloc((size_t)n_sub, sizeof(dev_hg_layer_t));
    if (!C->layers) { free_hg_engine_ctx_locked(C); pthread_mutex_unlock(&g_dev_mu[dev]); return NULL; }

    size_t max_qkv = 256, max_conv = 256, max_z = 256, max_seq_y = 256, max_kv_d = 256, max_vh = 32;
    size_t max_moe_in = D, max_moe_ffn = 256, max_sh_ffn = 256, max_topk = 1;
    size_t max_qsa_qk = 0, max_qsa_sel = 0;
    if (hc_D > max_qkv) max_qkv = hc_D;

    for (int idx = 0; idx < n_sub; idx++) {
        const hg_layer_desc_t *SL = &desc->layers[l_lo + idx];
        dev_hg_layer_t *DL = &C->layers[idx];
        DL->seq_kind = SL->seq_kind;
        DL->ffn_kind = SL->ffn_kind;
        DL->gdn_gate_sigmoid = SL->gdn_gate_sigmoid;
        if (!upload_f32_1d(SL->in_ln, D, &DL->d_in_ln) ||
            !upload_f32_1d(SL->post_ln, D, &DL->d_post_ln)) {
            free_hg_engine_ctx_locked(C); pthread_mutex_unlock(&g_dev_mu[dev]); return NULL;
        }
        if (desc->hc_count > 1u) {
            if (!upload_f32_1d(SL->attn_hc_norm, hc_D, &DL->d_attn_hc_norm) ||
                !upload_f32_1d(SL->attn_hc_inj, (size_t)desc->hc_count * hc_D, &DL->d_attn_hc_inj) ||
                !upload_hg_dev_mat(C, &SL->attn_hc_dn, &DL->attn_hc_dn) ||
                !upload_hg_dev_mat(C, &SL->attn_hc_up, &DL->attn_hc_up) ||
                !upload_f32_1d(SL->mlp_hc_norm, hc_D, &DL->d_mlp_hc_norm) ||
                !upload_f32_1d(SL->mlp_hc_inj, (size_t)desc->hc_count * hc_D, &DL->d_mlp_hc_inj) ||
                !upload_hg_dev_mat(C, &SL->mlp_hc_dn, &DL->mlp_hc_dn) ||
                !upload_hg_dev_mat(C, &SL->mlp_hc_up, &DL->mlp_hc_up)) {
                free_hg_engine_ctx_locked(C); pthread_mutex_unlock(&g_dev_mu[dev]); return NULL;
            }
        }
        if (SL->has_ple) {
            DL->has_ple = 1;
            C->any_ple_in_stage = 1;
            DL->ple_conv_dilation = SL->ple_conv_dilation > 0u ? SL->ple_conv_dilation : 3u;
            DL->ple_hist_elems_per_slot = (size_t)(3u * DL->ple_conv_dilation) * hc_D;
            size_t ph_b = (size_t)C->max_slots * DL->ple_hist_elems_per_slot * sizeof(float);
            if (!upload_f32_1d(SL->ple_norm_key, hc_D, &DL->d_ple_norm_key) ||
                !upload_f32_1d(SL->ple_norm_query, hc_D, &DL->d_ple_norm_query) ||
                !upload_f32_1d(SL->ple_norm_conv, hc_D, &DL->d_ple_norm_conv) ||
                !upload_f32_1d(SL->ple_conv_w, hc_D * 4u, &DL->d_ple_conv_w) ||
                !upload_hg_dev_mat(C, &SL->ple_key_proj, &DL->ple_key_proj) ||
                !upload_hg_dev_mat(C, &SL->ple_val_proj, &DL->ple_val_proj) ||
                cudaMalloc(&DL->d_ple_conv_hist, ph_b) != cudaSuccess) {
                cudaGetLastError();
                free_hg_engine_ctx_locked(C); pthread_mutex_unlock(&g_dev_mu[dev]); return NULL;
            }
            cudaMemset(DL->d_ple_conv_hist, 0, ph_b);
        }
        if (SL->has_qsa_indexer) {
            DL->has_qsa_indexer    = 1;
            DL->qsa_n_heads        = SL->qsa_n_heads > 0u ? SL->qsa_n_heads : 4u;
            DL->qsa_head_dim       = SL->qsa_head_dim > 0u ? SL->qsa_head_dim : 128u;
            DL->qsa_budget         = SL->qsa_budget > 0u ? SL->qsa_budget : 2048u;
            DL->qsa_compress_ratio = SL->qsa_compress_ratio > 0u ? SL->qsa_compress_ratio : 4u;
            DL->qsa_max_groups     = ((uint32_t)C->max_seq + DL->qsa_compress_ratio - 1u) / DL->qsa_compress_ratio;
            size_t qk_d = (size_t)(DL->qsa_n_heads + 1u) * DL->qsa_head_dim;
            size_t sel_d = (size_t)DL->qsa_budget + DL->qsa_compress_ratio + 4u;
            if (qk_d > max_qsa_qk) max_qsa_qk = qk_d;
            if (sel_d > max_qsa_sel) max_qsa_sel = sel_d;
            size_t tail_b = (size_t)C->max_slots * DL->qsa_compress_ratio * DL->qsa_head_dim * sizeof(float);
            size_t comp_b = (size_t)C->max_slots * DL->qsa_max_groups * DL->qsa_head_dim * sizeof(uint16_t);
            if (!upload_f32_1d(SL->qsa_qn, DL->qsa_head_dim, &DL->d_qsa_qn) ||
                !upload_f32_1d(SL->qsa_kn, DL->qsa_head_dim, &DL->d_qsa_kn) ||
                !upload_hg_dev_mat(C, &SL->qsa_qk_proj, &DL->qsa_qk_proj) ||
                cudaMalloc(&DL->d_qsa_tail, tail_b) != cudaSuccess ||
                cudaMalloc(&DL->d_qsa_k_comp, comp_b) != cudaSuccess) {
                cudaGetLastError();
                free_hg_engine_ctx_locked(C); pthread_mutex_unlock(&g_dev_mu[dev]); return NULL;
            }
            cudaMemset(DL->d_qsa_tail, 0, tail_b);
        }

        if (SL->seq_kind == HG_SEQ_GQA) {
            DL->n_heads       = SL->n_heads;
            DL->n_kv_heads    = SL->n_kv_heads;
            DL->head_dim      = SL->head_dim;
            DL->rot_dim       = SL->rot_dim;
            DL->has_attn_gate = SL->has_attn_gate;
            DL->attn_scale    = SL->attn_scale;
            size_t kv_dim = (size_t)SL->n_kv_heads * SL->head_dim;
            size_t q_dim  = (size_t)SL->n_heads * SL->head_dim * (SL->has_attn_gate ? 2u : 1u);
            if (q_dim > max_qkv) max_qkv = q_dim;
            if (kv_dim > max_kv_d) max_kv_d = kv_dim;
            if ((size_t)SL->n_heads * SL->head_dim > max_seq_y) max_seq_y = (size_t)SL->n_heads * SL->head_dim;
            size_t kv_b = (size_t)C->max_seq * kv_dim * sizeof(uint16_t);
            if (!upload_f32_1d(SL->qn, SL->head_dim, &DL->d_qn) ||
                !upload_f32_1d(SL->kn, SL->head_dim, &DL->d_kn) ||
                !upload_hg_dev_mat(C, &SL->q, &DL->q) ||
                !upload_hg_dev_mat(C, &SL->k, &DL->k) ||
                !upload_hg_dev_mat(C, &SL->v, &DL->v) ||
                !upload_hg_dev_mat(C, &SL->o, &DL->o) ||
                cudaMalloc(&DL->d_k_cache, kv_b) != cudaSuccess ||
                cudaMalloc(&DL->d_v_cache, kv_b) != cudaSuccess) {
                cudaGetLastError();
                free_hg_engine_ctx_locked(C); pthread_mutex_unlock(&g_dev_mu[dev]); return NULL;
            }
        } else if (SL->seq_kind == HG_SEQ_GDN || SL->seq_kind == HG_SEQ_MAMBA2) {
            DL->conv_channels = SL->conv_channels;
            DL->conv_taps     = SL->conv_taps > 0 ? SL->conv_taps : 4u;
            DL->n_v_heads     = SL->n_v_heads;
            DL->n_k_heads     = SL->n_k_heads;
            DL->ssm_d_state   = SL->ssm_d_state;
            DL->ssm_n_groups  = SL->ssm_n_groups;
            DL->norm_groups   = SL->norm_groups;
            DL->qkv_dim       = SL->qkv_dim;
            DL->z_dim         = SL->z_dim;
            DL->inner_dim     = SL->inner_dim;
            if (DL->conv_taps != 4u ||
                (SL->seq_kind == HG_SEQ_GDN && (SL->n_v_heads == 0u || SL->z_dim != SL->n_v_heads * 128u)) ||
                (SL->seq_kind == HG_SEQ_MAMBA2 && SL->ssm_d_state != 128u)) {
                free_hg_engine_ctx_locked(C); pthread_mutex_unlock(&g_dev_mu[dev]); return NULL;
            }
            if (SL->qkv_dim > max_qkv) max_qkv = SL->qkv_dim;
            if (SL->conv_channels > max_conv) max_conv = SL->conv_channels;
            if (SL->z_dim > max_z) max_z = SL->z_dim;
            if (SL->inner_dim > max_seq_y) max_seq_y = SL->inner_dim;
            if (SL->z_dim > max_seq_y) max_seq_y = SL->z_dim;
            if (SL->n_v_heads > max_vh) max_vh = SL->n_v_heads;

            size_t sub_n_len = (SL->seq_kind == HG_SEQ_GDN) ? (SL->z_dim / SL->n_v_heads) : SL->inner_dim;
            DL->conv_elems_per_slot = (size_t)(DL->conv_taps - 1u) * SL->conv_channels;
            DL->rec_elems_per_slot = (SL->seq_kind == HG_SEQ_GDN)
                ? ((size_t)SL->n_v_heads * 128u * 128u)
                : ((size_t)SL->inner_dim * SL->ssm_d_state);

            size_t rec_b  = (size_t)C->max_slots * DL->rec_elems_per_slot * sizeof(float);
            size_t conv_b = (size_t)C->max_slots * DL->conv_elems_per_slot * sizeof(float);
            if (!upload_f32_1d(SL->conv_w, (size_t)SL->conv_channels * DL->conv_taps, &DL->d_conv_w) ||
                !upload_f32_1d(SL->conv_b, SL->conv_channels, &DL->d_conv_b) ||
                !upload_f32_1d(SL->a_w, (size_t)SL->n_v_heads * D, &DL->d_a_w) ||
                !upload_f32_1d(SL->b_w, (size_t)SL->n_v_heads * D, &DL->d_b_w) ||
                !upload_f32_1d(SL->neg_exp_A, SL->n_v_heads, &DL->d_neg_exp_A) ||
                !upload_f32_1d(SL->dt_bias, SL->n_v_heads, &DL->d_dt_bias) ||
                !upload_f32_1d(SL->D_skip, SL->n_v_heads, &DL->d_D_skip) ||
                !upload_f32_1d(SL->sub_norm, sub_n_len, &DL->d_sub_norm) ||
                !upload_hg_dev_mat(C, &SL->qkv, &DL->qkv) ||
                !upload_hg_dev_mat(C, &SL->z, &DL->z) ||
                !upload_hg_dev_mat(C, &SL->dt_proj, &DL->dt_proj) ||
                !upload_hg_dev_mat(C, &SL->seq_out, &DL->seq_out) ||
                cudaMalloc(&DL->d_rec_state, rec_b) != cudaSuccess ||
                cudaMalloc(&DL->d_conv_hist, conv_b) != cudaSuccess) {
                cudaGetLastError();
                free_hg_engine_ctx_locked(C); pthread_mutex_unlock(&g_dev_mu[dev]); return NULL;
            }
            cudaMemset(DL->d_rec_state, 0, rec_b);
            cudaMemset(DL->d_conv_hist, 0, conv_b);
        }

        if (SL->ffn_kind == HG_FFN_MOE) {
            DL->n_experts_routed = SL->n_experts_routed;
            DL->n_experts_stored = SL->n_experts_stored;
            DL->top_k            = SL->top_k;
            DL->moe_in_dim       = SL->moe_in_dim;
            DL->moe_ffn_dim      = SL->moe_ffn_dim;
            DL->shared_ffn_dim   = SL->shared_ffn_dim;
            DL->exp_stride       = SL->exp_stride;
            DL->up_tiles_off     = SL->up_tiles_off;
            DL->dn_blob_off      = SL->dn_blob_off;
            DL->router_mode      = SL->router_mode;
            DL->up_act_mode      = SL->up_act_mode;
            DL->sh_act_mode      = SL->sh_act_mode;
            DL->bf16_round       = SL->bf16_round;
            DL->has_latent_proj  = SL->has_latent_proj;
            DL->routed_scale     = SL->routed_scale > 0.0f ? SL->routed_scale : 1.0f;
            if (SL->n_experts_routed > max_qkv) max_qkv = SL->n_experts_routed;
            if (SL->moe_in_dim > max_moe_in) max_moe_in = SL->moe_in_dim;
            if (SL->moe_ffn_dim > max_moe_ffn) max_moe_ffn = SL->moe_ffn_dim;
            if (SL->shared_ffn_dim > max_sh_ffn) max_sh_ffn = SL->shared_ffn_dim;
            if (SL->top_k > max_topk) max_topk = SL->top_k;
            if (SL->moe_ffn_dim > C->max_k) C->max_k = SL->moe_ffn_dim;

            size_t exp_b = (size_t)SL->n_experts_stored * (size_t)SL->exp_stride;
            if (!upload_f32_1d(SL->gate_w, (size_t)SL->n_experts_routed * D, &DL->d_gate_w) ||
                !upload_f32_1d(SL->gate_b, SL->n_experts_routed, &DL->d_gate_b) ||
                !upload_f32_1d(SL->sh_g, D, &DL->d_sh_g) ||
                !upload_f32_1d(SL->pre_diag_up, SL->moe_in_dim, &DL->d_pre_diag_up) ||
                !upload_hg_dev_mat(C, &SL->fc1, &DL->fc1) ||
                !upload_hg_dev_mat(C, &SL->fc2, &DL->fc2) ||
                !upload_hg_dev_mat(C, &SL->sh_up, &DL->sh_up) ||
                !upload_hg_dev_mat(C, &SL->sh_dn, &DL->sh_dn) ||
                cudaMalloc(&DL->d_exp_base, exp_b) != cudaSuccess) {
                cudaGetLastError();
                free_hg_engine_ctx_locked(C); pthread_mutex_unlock(&g_dev_mu[dev]); return NULL;
            }
            cudaMemcpy(DL->d_exp_base, SL->exp_base, exp_b, cudaMemcpyHostToDevice);
            release_host_pages(SL->exp_base, exp_b);
        } else if (SL->ffn_kind == HG_FFN_DENSE) {
            DL->shared_ffn_dim = SL->shared_ffn_dim;
            DL->sh_act_mode    = SL->sh_act_mode;
            DL->bf16_round     = SL->bf16_round;
            if (SL->shared_ffn_dim > max_sh_ffn) max_sh_ffn = SL->shared_ffn_dim;
            if (!upload_hg_dev_mat(C, &SL->sh_up, &DL->sh_up) ||
                !upload_hg_dev_mat(C, &SL->sh_dn, &DL->sh_dn)) {
                free_hg_engine_ctx_locked(C); pthread_mutex_unlock(&g_dev_mu[dev]); return NULL;
            }
        }
    }

    size_t tcap = (max_topk > 12) ? 256u : 512u;
    size_t ocap = (size_t)C->max_slots < 32u ? 32u : (size_t)C->max_slots;
    size_t pcap = tcap * max_topk;
    size_t meta_ints = 8u * tcap;
    size_t z_nb = (max_moe_ffn + 127u) >> 7;
    if (z_nb < 1u) z_nb = 1u;
    uint32_t hc_lr = (C->hc_lowrank > 0u) ? C->hc_lowrank : 256u;

    if ((!has_emb && cudaHostAlloc((void **)&C->h_pipe_in,  tcap * hc_D * sizeof(float), cudaHostAllocDefault) != cudaSuccess) ||
        (!has_head && cudaHostAlloc((void **)&C->h_pipe_out, tcap * hc_D * sizeof(float), cudaHostAllocDefault) != cudaSuccess) ||
        cudaMalloc(&C->d_step_meta, meta_ints * sizeof(int)) != cudaSuccess ||
        cudaHostAlloc((void **)&C->h_step_pin, meta_ints * sizeof(int), cudaHostAllocDefault) != cudaSuccess ||
        (C->any_ple_in_stage && cudaMalloc(&C->d_ple_in, tcap * D * sizeof(float)) != cudaSuccess) ||
        (C->any_ple_in_stage && cudaHostAlloc((void **)&C->h_ple_pin, tcap * D * sizeof(float), cudaHostAllocDefault) != cudaSuccess) ||
        (C->hc_count > 1u && cudaMalloc(&C->d_hc_normed, tcap * hc_D * sizeof(float)) != cudaSuccess) ||
        (C->hc_count > 1u && cudaMalloc(&C->d_hc_low,    tcap * hc_lr * sizeof(float)) != cudaSuccess) ||
        (C->hc_count > 1u && cudaMalloc(&C->d_hc_up_out, tcap * hc_D * sizeof(float)) != cudaSuccess) ||
        (C->hc_count > 1u && cudaMalloc(&C->d_hc_inj_w,  tcap * C->hc_count * sizeof(float)) != cudaSuccess) ||
        (max_qsa_qk > 0u && cudaMalloc(&C->d_qsa_qk_buf,  tcap * max_qsa_qk * sizeof(float)) != cudaSuccess) ||
        (max_qsa_sel > 0u && cudaMalloc(&C->d_qsa_sel_idx, tcap * max_qsa_sel * sizeof(int)) != cudaSuccess) ||
        (has_head && cudaMalloc(&C->d_argmax, ocap * sizeof(int)) != cudaSuccess) ||
        (has_head && cudaHostAlloc((void **)&C->h_argmax_pin, ocap * sizeof(int), cudaHostAllocDefault) != cudaSuccess) ||
        (has_head && cudaMalloc(&C->d_sample_params, sizeof(hg_sample_params_t)) != cudaSuccess) ||
        (has_head && cudaHostAlloc((void **)&C->h_sample_pin, sizeof(hg_sample_params_t), cudaHostAllocDefault) != cudaSuccess) ||
        (has_head && cudaMalloc(&C->d_sample_cand_v, ocap * 1024u * sizeof(float)) != cudaSuccess) ||
        (has_head && cudaMalloc(&C->d_sample_cand_i, ocap * 1024u * sizeof(int)) != cudaSuccess) ||
        cudaMalloc(&C->d_x,        tcap * hc_D * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&C->d_u,        tcap * D * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&C->d_qkv_buf,  tcap * max_qkv * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&C->d_conv_act, tcap * max_conv * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&C->d_z_buf,    tcap * max_z * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&C->d_seq_mid,  tcap * max_seq_y * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&C->d_seq_y,    tcap * max_seq_y * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&C->d_branch_o, tcap * D * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&C->d_g_val,    tcap * max_vh * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&C->d_beta_val, tcap * max_vh * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&C->d_k_buf,    tcap * max_kv_d * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&C->d_v_buf,    tcap * max_kv_d * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&C->d_lat_in,   tcap * max_moe_in * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&C->d_pair_tok,  pcap * sizeof(int)) != cudaSuccess ||
        cudaMalloc(&C->d_pair_slot, pcap * sizeof(int)) != cudaSuccess ||
        cudaMalloc(&C->d_moe_sorted_p, pcap * sizeof(int)) != cudaSuccess ||
        cudaMalloc(&C->d_moe_bkt_slot, (((pcap + 3u) >> 2) + 272u) * sizeof(int)) != cudaSuccess ||
        cudaMalloc(&C->d_moe_bkt_off,  (((pcap + 3u) >> 2) + 272u) * sizeof(int)) != cudaSuccess ||
        cudaMalloc(&C->d_moe_bkt_cnt,  (((pcap + 3u) >> 2) + 272u) * sizeof(int)) != cudaSuccess ||
        cudaMalloc(&C->d_moe_num_bkts, sizeof(int)) != cudaSuccess ||
        cudaMalloc(&C->d_pair_w,    pcap * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&C->d_moe_hid,   pcap * max_moe_ffn * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&C->d_eout,      pcap * max_moe_in * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&C->d_moe_acc,   tcap * max_moe_in * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&C->d_moe_out,   tcap * D * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&C->d_sh_hid,    tcap * max_sh_ffn * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&C->d_sh_out,    tcap * D * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&C->d_attn_split, 8u * 64u * HG_FLASH_SPLITS * HG_FLASH_STRIDE * sizeof(float)) != cudaSuccess ||
        (has_head && cudaMalloc(&C->d_logits, ocap * C->vocab_size * sizeof(float)) != cudaSuccess) ||
        (has_emb && cudaMalloc(&C->d_soft_in, 4096u * D * sizeof(float)) != cudaSuccess) ||
        cudaMalloc(&C->d_mrope_pos3, tcap * 3u * sizeof(int)) != cudaSuccess ||
        cudaMalloc(&C->d_slot_rope_delta, (size_t)C->max_slots * sizeof(int)) != cudaSuccess ||
        (has_head && cudaMalloc(&C->d_l39_last, D * sizeof(float)) != cudaSuccess) ||
        cudaMalloc(&C->d_xq,        tcap * C->max_k) != cudaSuccess ||
        cudaMalloc(&C->d_xsc,       tcap * ((C->max_k + 127u) >> 7) * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&C->d_zq,        pcap * max_moe_ffn) != cudaSuccess ||
        cudaMalloc(&C->d_zsc,       pcap * z_nb * sizeof(float)) != cudaSuccess) {
        cudaGetLastError();
        free_hg_engine_ctx_locked(C);
        pthread_mutex_unlock(&g_dev_mu[dev]);
        return NULL;
    }
    if (C->d_slot_rope_delta) {
        cudaMemset(C->d_slot_rope_delta, 0, (size_t)C->max_slots * sizeof(int));
    }
    if (C->d_l39_last) {
        cudaMemset(C->d_l39_last, 0, D * sizeof(float));
    }
    C->tok_cap   = tcap;
    C->out_cap   = ocap;
    C->max_top_k = max_topk;
    if (has_head && C->h_sample_pin && C->d_sample_params) {
        C->h_sample_pin->temperature = 0.0f;
        C->h_sample_pin->top_p       = 1.0f;
        C->h_sample_pin->rng_seed    = 0ULL;
        cudaMemcpy(C->d_sample_params, C->h_sample_pin, sizeof(hg_sample_params_t), cudaMemcpyHostToDevice);
    }

    int8_t lut_s8[16];
    if (desc->lut16_u8) {
        for (int i = 0; i < 16; i++) lut_s8[i] = (int8_t)((int)desc->lut16_u8[i] - 128);
    } else {
        static const int8_t def16[16] = {-127,-96,-75,-58,-44,-31,-18,-6,6,18,31,44,58,75,96,127};
        memcpy(lut_s8, def16, 16);
    }
    cudaMemcpyToSymbol(c_lut16_acc, lut_s8, 16);
    C->active = 1;
    pthread_mutex_unlock(&g_dev_mu[dev]);
    return C;
}

extern "C" void *hg_engine_gpu_init(const hg_model_desc_t *desc) {
    if (!desc || desc->n_layers <= 0 || desc->d_model == 0 || desc->vocab_size == 0) return NULL;
    pthread_mutex_lock(&g_mu);
    ensure_init_locked();
    if (!g_enabled || g_n_gpus <= 0) {
        pthread_mutex_unlock(&g_mu);
        return NULL;
    }
    int n_devs = g_n_gpus;
    int devs[8];
    for (int i = 0; i < n_devs; i++) devs[i] = g_gpus[i];
    pthread_mutex_unlock(&g_mu);

    /* 1. Try fitting the entire model onto a single GPU (`devs[0]`) when sufficient VRAM is free */
    size_t est_b = 0;
    for (int l = 0; l < desc->n_layers; l++) {
        const hg_layer_desc_t *SL = &desc->layers[l];
        if (SL->ffn_kind == HG_FFN_MOE) est_b += (size_t)SL->n_experts_stored * (size_t)SL->exp_stride;
    }
    cudaSetDevice(devs[0]);
    size_t free0 = 0, tot0 = 0;
    cudaMemGetInfo(&free0, &tot0);
    if (n_devs == 1 || free0 > est_b + ((size_t)4096 << 20)) {
        hg_engine_gpu_ctx_t *single = hg_engine_gpu_init_dev(desc, devs[0], 0, desc->n_layers, 1, 1);
        if (single) return (void *)single;
        if (n_devs == 1) return NULL;
    }

    /* 2. Multi-GPU Pipeline Layer Sharding (`P = n_devs` GPUs, e.g. `4x RTX 3090` / `4x RTX 4090` for `120B`!) */
    int P = n_devs;
    if (P > desc->n_layers) P = desc->n_layers;
    if (P > 8) P = 8;
    hg_engine_gpu_ctx_t *parent = (hg_engine_gpu_ctx_t *)calloc(1, sizeof(hg_engine_gpu_ctx_t));
    if (!parent) return NULL;
    parent->n_stages   = P;
    parent->n_layers   = desc->n_layers;
    parent->max_seq    = desc->max_seq > 0 ? desc->max_seq : 16384;
    parent->max_slots  = desc->max_slots > 0 ? desc->max_slots : 16;
    parent->d_model    = desc->d_model;
    parent->vocab_size = desc->vocab_size;
    parent->hc_count   = desc->hc_count;
    parent->hc_lowrank = desc->hc_lowrank;
    parent->bf16_round = desc->bf16_round;
    parent->rms_eps    = desc->rms_eps > 0.0f ? desc->rms_eps : 1e-6f;

    for (int s = 0; s < P; s++) {
        int l_lo = (s * desc->n_layers) / P;
        int l_hi = ((s + 1) * desc->n_layers) / P;
        parent->stages[s] = hg_engine_gpu_init_dev(desc, devs[s], l_lo, l_hi, s == 0 ? 1 : 0, s == P - 1 ? 1 : 0);
        if (!parent->stages[s]) {
            hg_engine_gpu_free(parent);
            return NULL;
        }
    }
    hg_engine_gpu_ctx_t *last = parent->stages[P - 1];
    parent->dev       = last->dev;
    parent->tok_cap   = parent->stages[0]->tok_cap;
    parent->out_cap   = parent->stages[0]->out_cap;
    parent->max_top_k = parent->stages[0]->max_top_k;
    for (int s = 1; s < P; s++) {
        if (parent->stages[s]->tok_cap < parent->tok_cap) parent->tok_cap = parent->stages[s]->tok_cap;
        if (parent->stages[s]->out_cap < parent->out_cap) parent->out_cap = parent->stages[s]->out_cap;
        if (parent->stages[s]->max_top_k > parent->max_top_k) parent->max_top_k = parent->stages[s]->max_top_k;
    }
    parent->active    = 1;
    return (void *)parent;
}

static void emit_hc_mix_step(
    hg_engine_gpu_ctx_t *C, const float *d_x_hc, const float *d_hc_norm,
    const dev_hg_mat_t *dn, const dev_hg_mat_t *up, const float *d_inj_mat,
    float *d_out_u, float *d_out_inj_w, int T, cudaStream_t st
) {
    int D  = (int)C->d_model;
    int hc = (int)C->hc_count;
    int lr = (int)(C->hc_lowrank > 0u ? C->hc_lowrank : 256u);
    k_hg_group_rmsnorm<<<dim3((unsigned int)hc, (unsigned int)T), 256, 0, st>>>(
        d_x_hc, d_hc_norm, C->d_hc_normed, T, hc, D, C->rms_eps
    );
    hg_dev_matmul(C, dn, C->d_hc_normed, C->d_hc_low, T, 0, st);
    int n_lr = T * lr;
    k_hg_silu_scale_inplace<<<(n_lr + 255) / 256, 256, 0, st>>>(C->d_hc_low, n_lr, 1.0f / (float)hc);
    hg_dev_matmul(C, up, C->d_hc_low, C->d_hc_up_out, T, 0, st);
    int n_td = T * D;
    k_hg_hc_mix_out<<<(n_td + 255) / 256, 256, 0, st>>>(
        C->d_hc_normed, C->d_hc_up_out, d_out_u, T, hc, D
    );
    if (d_inj_mat && d_out_inj_w) {
        k_hg_hc_inj_weights<<<dim3((unsigned int)hc, (unsigned int)T), 256, 0, st>>>(
            C->d_hc_normed, d_inj_mat, d_out_inj_w, T, hc, D
        );
    }
}

/* Fused CUDA-Graph-Safe AGENTS.md Conscience Residual LoRA:
 *   u <- u + scale * lora_b(silu(lora_a(LayerNorm(u))))
 *   1 block (256 threads) per row `r = blockIdx.x`, D <= 4096, rank <= 64 (<5 us on RTX 3090).
 */
__global__ void k_hg_conscience_residual_lora(
    float * __restrict__ d_u,
    const float * __restrict__ d_ln_w,
    const float * __restrict__ d_ln_b,
    const float * __restrict__ d_lora_a, /* [rank, D] */
    const float * __restrict__ d_lora_b, /* [D, rank] */
    int D, int rank, float scale
) {
    int r   = blockIdx.x;
    int tid = threadIdx.x;
    float *u = d_u + (size_t)r * (size_t)D;

    __shared__ float s_sum[256];
    __shared__ float s_sq[256];
    __shared__ float s_norm[4096];
    __shared__ float s_hid[64];

    float l_sum = 0.0f, l_sq = 0.0f;
    for (int i = tid; i < D; i += 256) {
        float v = u[i];
        l_sum += v;
        l_sq  += v * v;
    }
    s_sum[tid] = l_sum;
    s_sq[tid]  = l_sq;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            s_sum[tid] += s_sum[tid + s];
            s_sq[tid]  += s_sq[tid + s];
        }
        __syncthreads();
    }
    float mean = s_sum[0] / (float)D;
    float var  = fmaxf(0.0f, s_sq[0] / (float)D - mean * mean);
    float inv_std = rsqrtf(var + 1e-5f);

    for (int i = tid; i < D; i += 256) {
        s_norm[i] = (u[i] - mean) * inv_std * d_ln_w[i] + d_ln_b[i];
    }
    __syncthreads();

    /* 8 warps per block: each warp reduces rows `k = warp_id; k < rank; k += 8` */
    int warp_id = tid >> 5;
    int lane    = tid & 31;
    for (int k = warp_id; k < rank; k += 8) {
        const float *a_row = d_lora_a + (size_t)k * (size_t)D;
        float acc = 0.0f;
        for (int i = lane; i < D; i += 32) {
            acc += a_row[i] * s_norm[i];
        }
        for (int off = 16; off > 0; off >>= 1) {
            acc += __shfl_down_sync(0xffffffffu, acc, off);
        }
        if (lane == 0) {
            /* SiLU(z) = z / (1 + exp(-z)) */
            s_hid[k] = acc / (1.0f + expf(-acc));
        }
    }
    __syncthreads();

    for (int i = tid; i < D; i += 256) {
        const float *b_row = d_lora_b + (size_t)i * (size_t)rank;
        float delta = 0.0f;
        for (int k = 0; k < rank; k++) {
            delta += b_row[k] * s_hid[k];
        }
        u[i] += scale * delta;
    }
}

static inline void emit_conscience_residual_lora_if_present(hg_engine_gpu_ctx_t *C, int cnt, cudaStream_t st) {
    if (C->has_conscience_lora && cnt > 0 && C->conscience_rank > 0) {
        k_hg_conscience_residual_lora<<<cnt, 256, 0, st>>>(
            C->d_u, C->d_conscience_ln_w, C->d_conscience_ln_b,
            C->d_conscience_a, C->d_conscience_b,
            (int)C->d_model, C->conscience_rank, C->conscience_scale
        );
    }
}

static void emit_final_head_norm(hg_engine_gpu_ctx_t *C, const int *d_rows, int cnt, cudaStream_t st) {
    int D = (int)C->d_model;
    if (C->hc_count > 1u) {
        int hc_D = (int)C->hc_count * D;
        int tot  = cnt * hc_D;
        k_hg_gather_rows_strided<<<(tot + 255) / 256, 256, 0, st>>>(C->d_x, d_rows, C->d_qkv_buf, cnt, hc_D);
        emit_hc_mix_step(C, C->d_qkv_buf, C->d_final_hc_norm, &C->final_hc_dn, &C->final_hc_up, NULL, C->d_u, NULL, cnt, st);
    } else {
        k_hg_gather_rmsnorm_generic<<<cnt, 256, 0, st>>>(
            C->d_x, d_rows, C->d_norm_w, C->d_u, D, C->rms_eps, C->bf16_round
        );
    }
    emit_conscience_residual_lora_if_present(C, cnt, st);
    if (C->d_l39_last && cnt > 0 && !C->in_mtp_verify) {
        cudaMemcpyAsync(
            C->d_l39_last, C->d_u + (size_t)(cnt - 1) * (size_t)D,
            (size_t)D * sizeof(float), cudaMemcpyDeviceToDevice, st
        );
    }
}

static void emit_single_hg_layer_ops(
    hg_engine_gpu_ctx_t *C, dev_hg_layer_t *L,
    int T, int n_runs, int slot_stride,
    const int *d_slots, const int *d_pos, const hg_slot_run_t *d_runs,
    const int *d_mrope_wave_pos3,
    int save_t0, cudaStream_t st
) {
    int D  = (int)C->d_model;
    int hc = (C->hc_count > 1u) ? (int)C->hc_count : 1;
    int hc_D = hc * D;
    int td_elems   = T * D;
    int thcd_elems = T * hc_D;
    int lin_act    = C->bf16_round ? 4 : 0;
    const int *d_ids = C->d_step_meta;

    if (L->has_ple && C->d_ple_in) {
        hg_dev_matmul(C, &L->ple_key_proj, C->d_ple_in, C->d_qkv_buf, T, 0, st);
        hg_dev_matmul(C, &L->ple_val_proj, C->d_ple_in, C->d_u,       T, 0, st);
        k_hg_group_rmsnorm<<<dim3((unsigned int)hc, (unsigned int)T), 256, 0, st>>>(
            C->d_qkv_buf, L->d_ple_norm_key, C->d_qkv_buf, T, hc, D, C->rms_eps
        );
        k_hg_group_rmsnorm<<<dim3((unsigned int)hc, (unsigned int)T), 256, 0, st>>>(
            C->d_x, L->d_ple_norm_query, C->d_hc_normed, T, hc, D, C->rms_eps
        );
        k_hg_ple_gate_value<<<dim3((unsigned int)hc, (unsigned int)T), 256, 0, st>>>(
            C->d_qkv_buf, C->d_hc_normed, C->d_u, d_ids, T, hc, D, C->d_hc_up_out
        );
        k_hg_group_rmsnorm<<<dim3((unsigned int)hc, (unsigned int)T), 256, 0, st>>>(
            C->d_hc_up_out, L->d_ple_norm_conv, C->d_hc_normed, T, hc, D, C->rms_eps
        );
        int p_blocks = (hc_D + 255) / 256;
        k_hg_ple_zero_soft_rows<<<dim3((unsigned int)p_blocks, (unsigned int)T), 256, 0, st>>>(
            C->d_hc_normed, d_ids, T, hc_D
        );
        k_hg_ple_dilated_conv_add<<<dim3((unsigned int)p_blocks, (unsigned int)T), 256, 0, st>>>(
            C->d_hc_normed, C->d_hc_up_out, L->d_ple_conv_w, L->d_ple_conv_hist,
            d_ids, d_slots, d_pos, T, hc_D, (int)L->ple_conv_dilation, C->d_x
        );
        if (save_t0 && L->d_ver_ple_t0) {
            size_t hist_len = (size_t)(3u * L->ple_conv_dilation);
            if (hist_len > 1u) {
                cudaMemcpyAsync(
                    L->d_ver_ple_t0, L->d_ple_conv_hist + hc_D,
                    (hist_len - 1u) * (size_t)hc_D * sizeof(float), cudaMemcpyDeviceToDevice, st
                );
            }
            cudaMemcpyAsync(
                L->d_ver_ple_t0 + (hist_len - 1u) * (size_t)hc_D, C->d_hc_normed,
                (size_t)hc_D * sizeof(float), cudaMemcpyDeviceToDevice, st
            );
        }
        k_hg_ple_update_hist<<<dim3((unsigned int)p_blocks, (unsigned int)n_runs), 256, 0, st>>>(
            C->d_hc_normed, L->d_ple_conv_hist, d_runs, n_runs, hc_D, (int)L->ple_conv_dilation
        );
    }

    if (L->seq_kind != HG_SEQ_NONE) {
        if (hc > 1) {
            emit_hc_mix_step(C, C->d_x, L->d_attn_hc_norm, &L->attn_hc_dn, &L->attn_hc_up, L->d_attn_hc_inj, C->d_u, C->d_hc_inj_w, T, st);
        } else {
            k_hg_rmsnorm_generic<<<T, 256, 0, st>>>(C->d_x, L->d_in_ln, C->d_u, D, C->rms_eps, C->bf16_round);
        }

        if (L->seq_kind == HG_SEQ_GDN) {
            int c_blocks = ((int)L->conv_channels + 255) / 256;
            hg_dev_matmul(C, &L->qkv, C->d_u, C->d_qkv_buf, T, 0, st);
            hg_dev_matmul(C, &L->z,   C->d_u, C->d_z_buf,   T, 0, st);
            k_hg_conv1d_4tap_slotted<<<dim3((unsigned int)c_blocks, (unsigned int)T), 256, 0, st>>>(
                C->d_qkv_buf, (int)L->conv_channels, 0, (int)L->conv_channels,
                L->d_conv_w, L->d_conv_b, L->d_conv_hist, d_slots, d_pos, T, 0, C->d_conv_act
            );
            if (save_t0 && L->d_ver_conv_t0) {
                size_t ch = (size_t)L->conv_channels;
                cudaMemcpyAsync(L->d_ver_conv_t0, L->d_conv_hist + ch, 2u * ch * sizeof(float), cudaMemcpyDeviceToDevice, st);
                cudaMemcpyAsync(L->d_ver_conv_t0 + 2u * ch, C->d_qkv_buf, ch * sizeof(float), cudaMemcpyDeviceToDevice, st);
            }
            k_hg_update_conv_hist<<<dim3((unsigned int)c_blocks, (unsigned int)n_runs), 256, 0, st>>>(
                C->d_qkv_buf, (int)L->conv_channels, 0, (int)L->conv_channels,
                L->d_conv_hist, d_runs, n_runs
            );
            k_hg_gdn_gates<<<dim3(L->n_v_heads, (unsigned int)T), 256, 0, st>>>(
                C->d_u, L->d_a_w, L->d_b_w, L->d_neg_exp_A, L->d_dt_bias, D, (int)L->n_v_heads, T,
                C->d_g_val, C->d_beta_val
            );
            k_hg_gdn_recurrence_slotted<<<dim3(L->n_v_heads, (unsigned int)n_runs), 256, 0, st>>>(
                C->d_conv_act, (int)L->conv_channels, C->d_z_buf, (int)L->z_dim,
                C->d_g_val, C->d_beta_val, L->d_sub_norm, L->d_rec_state,
                save_t0 ? L->d_ver_rec_t0 : NULL,
                (int)L->n_v_heads, (int)L->n_k_heads, L->gdn_gate_sigmoid, C->rms_eps, d_runs, n_runs, C->d_seq_y
            );
            hg_dev_matmul(C, &L->seq_out, C->d_seq_y, C->d_branch_o, T, lin_act, st);
        } else if (L->seq_kind == HG_SEQ_MAMBA2) {
            int c_blocks = ((int)L->conv_channels + 255) / 256;
            int hd = (int)(L->inner_dim / L->n_v_heads);
            hg_dev_matmul(C, &L->qkv,     C->d_u, C->d_qkv_buf, T, lin_act, st);
            hg_dev_matmul(C, &L->dt_proj, C->d_u, C->d_g_val,   T, lin_act, st);
            k_hg_conv1d_4tap_slotted<<<dim3((unsigned int)c_blocks, (unsigned int)T), 256, 0, st>>>(
                C->d_qkv_buf, (int)L->qkv_dim, (int)L->inner_dim, (int)L->conv_channels,
                L->d_conv_w, L->d_conv_b, L->d_conv_hist, d_slots, d_pos, T, C->bf16_round, C->d_conv_act
            );
            k_hg_update_conv_hist<<<dim3((unsigned int)c_blocks, (unsigned int)n_runs), 256, 0, st>>>(
                C->d_qkv_buf, (int)L->qkv_dim, (int)L->inner_dim, (int)L->conv_channels,
                L->d_conv_hist, d_runs, n_runs
            );
            k_hg_mamba2_ssm_slotted<<<dim3(L->n_v_heads, (unsigned int)n_runs), 256, 0, st>>>(
                C->d_conv_act, (int)L->conv_channels, C->d_g_val, L->d_dt_bias,
                L->d_neg_exp_A, L->d_D_skip, L->d_rec_state,
                (int)L->n_v_heads, hd, (int)L->ssm_d_state, (int)L->ssm_n_groups, (int)L->inner_dim,
                C->bf16_round, d_runs, n_runs, C->d_seq_mid
            );
            k_hg_mamba2_gated_rmsnorm<<<dim3(L->norm_groups, (unsigned int)T), 256, 0, st>>>(
                C->d_qkv_buf, (int)L->qkv_dim, C->d_seq_mid, L->d_sub_norm,
                (int)L->inner_dim, (int)L->norm_groups, C->rms_eps, C->bf16_round, C->d_seq_y
            );
            hg_dev_matmul(C, &L->seq_out, C->d_seq_y, C->d_branch_o, T, lin_act, st);
        } else if (L->seq_kind == HG_SEQ_GQA) {
            hg_dev_matmul(C, &L->q, C->d_u, C->d_qkv_buf, T, lin_act, st);
            hg_dev_matmul(C, &L->k, C->d_u, C->d_k_buf,   T, lin_act, st);
            hg_dev_matmul(C, &L->v, C->d_u, C->d_v_buf,   T, lin_act, st);
            k_hg_gqa_prep_slotted<<<dim3(L->n_heads + L->n_kv_heads, (unsigned int)T), 256, 0, st>>>(
                C->d_qkv_buf, C->d_k_buf, C->d_v_buf, L->d_qn, L->d_kn, C->d_inv_freq,
                L->d_k_cache, L->d_v_cache, d_slots, d_pos,
                d_mrope_wave_pos3, C->d_slot_rope_delta,
                slot_stride,
                (int)L->n_heads, (int)L->n_kv_heads, (int)L->head_dim, (int)L->rot_dim,
                L->has_attn_gate, C->rms_eps
            );
            if (L->has_qsa_indexer) {
                hg_dev_matmul(C, &L->qsa_qk_proj, C->d_u, C->d_qsa_qk_buf, T, 0, st);
                k_hg_qsa_prep_q<<<dim3(L->qsa_n_heads, (unsigned int)T), 128, 0, st>>>(
                    C->d_qsa_qk_buf, L->d_qsa_qn, C->d_inv_freq, d_slots, d_pos,
                    d_mrope_wave_pos3, C->d_slot_rope_delta, T,
                    (int)L->qsa_n_heads, (int)L->qsa_head_dim, (int)L->rot_dim, C->rms_eps
                );
                k_hg_qsa_compress_k_runs<<<(unsigned int)n_runs, 128, 0, st>>>(
                    C->d_qsa_qk_buf, L->d_qsa_kn, C->d_inv_freq,
                    L->d_qsa_tail, save_t0 ? L->d_ver_qsa_tail_t0 : NULL, L->d_qsa_k_comp, d_runs, n_runs,
                    (int)L->qsa_n_heads, (int)L->qsa_head_dim, (int)L->rot_dim,
                    (int)L->qsa_compress_ratio, (int)L->qsa_max_groups, C->rms_eps
                );
            }
            int qsa_min_pos = (int)(L->qsa_budget + L->qsa_compress_ratio);
            if (qsa_min_pos < 32768) qsa_min_pos = 32768;
            if (L->has_qsa_indexer && C->max_pos_hint >= qsa_min_pos && C->d_qsa_sel_idx) {
                int sel_stride = (int)(L->qsa_budget + L->qsa_compress_ratio + 4u);
                k_hg_qsa_select_indices<<<(unsigned int)T, 256, 0, st>>>(
                    C->d_qsa_qk_buf, L->d_qsa_k_comp, d_slots, d_pos, T,
                    (int)L->qsa_n_heads, (int)L->qsa_head_dim, (int)L->qsa_budget,
                    (int)L->qsa_compress_ratio, (int)L->qsa_max_groups, C->d_qsa_sel_idx
                );
                k_hg_qsa_sparse_attn_slotted<<<dim3(L->n_heads, (unsigned int)T), 128, 0, st>>>(
                    C->d_qkv_buf, L->d_k_cache, L->d_v_cache, C->d_qsa_sel_idx, sel_stride,
                    C->d_seq_y, d_slots, slot_stride,
                    (int)L->n_heads, (int)L->n_kv_heads, (int)L->head_dim,
                    L->has_attn_gate, L->attn_scale, C->bf16_round
                );
            } else if (T <= 8 && L->head_dim <= 256u && L->n_heads <= 64u && C->d_attn_split) {
                k_hg_gqa_flash_splitk_part<<<dim3(L->n_heads, HG_FLASH_SPLITS, (unsigned int)T), 256, 0, st>>>(
                    C->d_qkv_buf, L->d_k_cache, L->d_v_cache, C->d_attn_split,
                    d_slots, d_pos, slot_stride,
                    (int)L->n_heads, (int)L->n_kv_heads, (int)L->head_dim,
                    L->has_attn_gate, L->attn_scale
                );
                k_hg_gqa_flash_splitk_reduce<<<dim3(L->n_heads, (unsigned int)T), 256, 0, st>>>(
                    C->d_qkv_buf, C->d_attn_split, C->d_seq_y,
                    (int)L->n_heads, (int)L->head_dim, L->has_attn_gate, C->bf16_round
                );
            } else if (T > 8 && L->head_dim == 256u && L->n_kv_heads > 0u && (L->n_heads % L->n_kv_heads) == 0u && (L->n_heads / L->n_kv_heads) == 8u && !hg_no_fast_prefill()) {
                unsigned int n_t2 = (unsigned int)((T + 1) >> 1);
                k_hg_gqa_prefill_grouped_slotted<<<dim3(L->n_kv_heads, n_t2), 256, 0, st>>>(
                    C->d_qkv_buf, L->d_k_cache, L->d_v_cache, C->d_seq_y,
                    d_slots, d_pos, slot_stride, T,
                    (int)L->n_heads, (int)L->n_kv_heads, L->has_attn_gate, L->attn_scale, C->bf16_round
                );
            } else {
                k_hg_gqa_attn_generic_slotted<<<dim3(L->n_heads, (unsigned int)T), 128, 0, st>>>(
                    C->d_qkv_buf, L->d_k_cache, L->d_v_cache, C->d_seq_y,
                    d_slots, d_pos, slot_stride,
                    (int)L->n_heads, (int)L->n_kv_heads, (int)L->head_dim,
                    L->has_attn_gate, L->attn_scale, C->bf16_round
                );
            }
            hg_dev_matmul(C, &L->o, C->d_seq_y, C->d_branch_o, T, lin_act, st);
        }

        if (hc > 1) {
            k_hg_hc_inject_add<<<(thcd_elems + 255) / 256, 256, 0, st>>>(
                C->d_x, C->d_branch_o, C->d_hc_inj_w, T, hc, D
            );
        } else {
            k_hg_add_residual<<<(td_elems + 255) / 256, 256, 0, st>>>(C->d_x, C->d_branch_o, td_elems, C->bf16_round);
        }
    }

    if (L->ffn_kind == HG_FFN_MOE) {
        if (hc > 1) {
            emit_hc_mix_step(C, C->d_x, L->d_mlp_hc_norm, &L->mlp_hc_dn, &L->mlp_hc_up, L->d_mlp_hc_inj, C->d_u, C->d_hc_inj_w, T, st);
        } else {
            const float *ln_w = L->d_post_ln ? L->d_post_ln : L->d_in_ln;
            k_hg_rmsnorm_generic<<<T, 256, 0, st>>>(C->d_x, ln_w, C->d_u, D, C->rms_eps, L->bf16_round);
        }

        int top_k   = (int)L->top_k;
        int n_pairs = T * top_k;
        int m_in    = (int)L->moe_in_dim;
        int m_ffn   = (int)L->moe_ffn_dim;
        int up_R    = (L->up_act_mode == 1 || L->up_act_mode == 2) ? (m_ffn * 2) : m_ffn;

        int r_blocks = ((int)L->n_experts_routed + 7) / 8;
        k_hg_moe_router_dots<<<dim3((unsigned int)r_blocks, (unsigned int)T), 256, 0, st>>>(
            C->d_u, L->d_gate_w, D, (int)L->n_experts_routed, T, C->d_qkv_buf
        );
        k_hg_moe_router_topk<<<T, 256, 0, st>>>(
            C->d_qkv_buf, L->d_gate_b, (int)L->n_experts_routed, top_k,
            L->router_mode, L->routed_scale, C->d_pair_tok, C->d_pair_slot, C->d_pair_w
        );

        const float *exp_in = C->d_u;
        if (L->has_latent_proj) {
            hg_dev_matmul(C, &L->fc1, C->d_u, C->d_lat_in, T, L->bf16_round ? 4 : 0, st);
            exp_in = C->d_lat_in;
        }

        k_hg_int32_rot_quant<<<dim3((unsigned int)(m_in >> 7), (unsigned int)T), 128, 0, st>>>(
            exp_in, L->d_pre_diag_up, T, m_in, C->d_xq, C->d_xsc
        );
        if (T >= 16 && L->n_experts_routed <= 256u && m_in <= 2048 && m_ffn <= 2048 && C->d_moe_sorted_p && !hg_no_fast_prefill()) {
            unsigned int max_bkts = (unsigned int)(((n_pairs + 3) >> 2) + (int)L->n_experts_routed + 16);
            k_moe_build_buckets_4<<<1, 256, 0, st>>>(
                C->d_pair_slot, C->d_pair_w, n_pairs, (int)L->n_experts_routed,
                C->d_moe_sorted_p, C->d_moe_bkt_slot, C->d_moe_bkt_off, C->d_moe_bkt_cnt, C->d_moe_num_bkts
            );
            k_moe_grouped_up_4<<<dim3((unsigned int)(up_R >> 4), max_bkts), 128, 0, st>>>(
                L->d_exp_base, L->exp_stride, L->up_tiles_off, up_R, m_in, 4, L->up_act_mode,
                C->d_xq, C->d_xsc, C->d_pair_tok,
                C->d_moe_sorted_p, C->d_moe_bkt_slot, C->d_moe_bkt_off, C->d_moe_bkt_cnt, C->d_moe_num_bkts,
                C->d_moe_hid
            );
            k_moe_pairs_rot_quant<<<dim3((unsigned int)(m_ffn >> 7), (unsigned int)n_pairs), 128, 0, st>>>(
                L->d_exp_base, L->exp_stride, L->dn_blob_off, C->d_moe_hid, C->d_pair_slot,
                m_ffn, n_pairs, C->d_zq, C->d_zsc
            );
            k_moe_grouped_down_det_4<<<dim3((unsigned int)(m_in >> 4), max_bkts), 128, 0, st>>>(
                L->d_exp_base, L->exp_stride, L->dn_blob_off, m_in, m_ffn, 4, L->bf16_round,
                C->d_zq, C->d_zsc, C->d_pair_w,
                C->d_moe_sorted_p, C->d_moe_bkt_slot, C->d_moe_bkt_off, C->d_moe_bkt_cnt, C->d_moe_num_bkts,
                C->d_eout
            );
        } else {
            k_moe_pairs_up<<<dim3((unsigned int)(up_R >> 4), (unsigned int)n_pairs), 128, 0, st>>>(
                L->d_exp_base, L->exp_stride, L->up_tiles_off, up_R, m_in, 4, L->up_act_mode,
                C->d_xq, C->d_xsc, C->d_pair_tok, C->d_pair_slot, C->d_moe_hid, n_pairs
            );
            k_moe_pairs_rot_quant<<<dim3((unsigned int)(m_ffn >> 7), (unsigned int)n_pairs), 128, 0, st>>>(
                L->d_exp_base, L->exp_stride, L->dn_blob_off, C->d_moe_hid, C->d_pair_slot,
                m_ffn, n_pairs, C->d_zq, C->d_zsc
            );
            k_moe_pairs_down_det<<<dim3((unsigned int)(m_in >> 4), (unsigned int)n_pairs), 128, 0, st>>>(
                L->d_exp_base, L->exp_stride, L->dn_blob_off, m_in, m_ffn, 4, L->bf16_round,
                C->d_zq, C->d_zsc, C->d_pair_slot, C->d_pair_w, C->d_eout, n_pairs
            );
        }

        float *routed_dst = L->has_latent_proj ? C->d_moe_acc : C->d_moe_out;
        int red_elems = T * m_in;
        k_uhg_moe_reduce_det<<<(red_elems + 255) / 256, 256, 0, st>>>(
            C->d_eout, routed_dst, T, top_k, m_in
        );
        if (L->has_latent_proj) {
            if (L->bf16_round) {
                k_hg_round_bf16_inplace<<<(red_elems + 255) / 256, 256, 0, st>>>(C->d_moe_acc, red_elems);
            }
            hg_dev_matmul(C, &L->fc2, C->d_moe_acc, C->d_moe_out, T, L->bf16_round ? 4 : 0, st);
        }

        if (L->sh_up.present) {
            hg_dev_matmul(C, &L->sh_up, C->d_u, C->d_sh_hid, T, L->sh_act_mode, st);
            hg_dev_matmul(C, &L->sh_dn, C->d_sh_hid, C->d_sh_out, T, L->bf16_round ? 4 : 0, st);
            if (L->d_sh_g) {
                k_uhg_shared_gate_add<<<T, 256, 0, st>>>(C->d_moe_out, C->d_sh_out, C->d_u, L->d_sh_g, T, D);
            } else {
                k_uhg_add_scaled<<<(td_elems + 255) / 256, 256, 0, st>>>(C->d_moe_out, C->d_sh_out, 1.0f, td_elems);
            }
        }
        if (hc > 1) {
            k_hg_hc_inject_add<<<(thcd_elems + 255) / 256, 256, 0, st>>>(
                C->d_x, C->d_moe_out, C->d_hc_inj_w, T, hc, D
            );
        } else {
            k_hg_add_residual<<<(td_elems + 255) / 256, 256, 0, st>>>(C->d_x, C->d_moe_out, td_elems, L->bf16_round);
        }
    } else if (L->ffn_kind == HG_FFN_DENSE) {
        if (hc > 1) {
            emit_hc_mix_step(C, C->d_x, L->d_mlp_hc_norm, &L->mlp_hc_dn, &L->mlp_hc_up, L->d_mlp_hc_inj, C->d_u, C->d_hc_inj_w, T, st);
        } else {
            const float *ln_w = L->d_post_ln ? L->d_post_ln : L->d_in_ln;
            k_hg_rmsnorm_generic<<<T, 256, 0, st>>>(C->d_x, ln_w, C->d_u, D, C->rms_eps, L->bf16_round);
        }
        hg_dev_matmul(C, &L->sh_up, C->d_u, C->d_sh_hid, T, L->sh_act_mode, st);
        hg_dev_matmul(C, &L->sh_dn, C->d_sh_hid, C->d_sh_out, T, L->bf16_round ? 4 : 0, st);
        if (hc > 1) {
            k_hg_hc_inject_add<<<(thcd_elems + 255) / 256, 256, 0, st>>>(
                C->d_x, C->d_sh_out, C->d_hc_inj_w, T, hc, D
            );
        } else {
            k_hg_add_residual<<<(td_elems + 255) / 256, 256, 0, st>>>(C->d_x, C->d_sh_out, td_elems, L->bf16_round);
        }
    }
}

static void emit_hg_engine_slotted_ops(
    hg_engine_gpu_ctx_t *C, int T, int n_runs, int slot_stride, int n_out, int do_lm_mode,
    const int *d_mrope_wave_pos3, cudaStream_t st
) {
    int D  = (int)C->d_model;
    int hc = (C->hc_count > 1u) ? (int)C->hc_count : 1;
    int hc_D = hc * D;
    int *d_ids      = C->d_step_meta;
    int *d_slots    = C->d_step_meta + T;
    int *d_pos      = C->d_step_meta + 2 * T;
    int *d_out_rows = C->d_step_meta + 3 * T;
    hg_slot_run_t *d_runs = reinterpret_cast<hg_slot_run_t *>(C->d_step_meta + 3 * T + n_out);
    size_t meta_ints = (size_t)(3 * T + n_out + 4 * n_runs);

    cudaMemcpyAsync(C->d_step_meta, C->h_step_pin, meta_ints * sizeof(int), cudaMemcpyHostToDevice, st);
    if (C->has_head && C->d_sample_params && C->h_sample_pin) {
        cudaMemcpyAsync(C->d_sample_params, C->h_sample_pin, sizeof(hg_sample_params_t), cudaMemcpyHostToDevice, st);
    }
    if (C->any_ple_in_stage && C->h_ple_pin) {
        cudaMemcpyAsync(C->d_ple_in, C->h_ple_pin, (size_t)T * (size_t)D * sizeof(float), cudaMemcpyHostToDevice, st);
    }

    if (C->has_emb) {
        float *emb_dst = (hc > 1) ? C->d_u : C->d_x;
        k_hg_embed_generic<<<dim3(C->d_model >> 7, (unsigned int)T), 128, 0, st>>>(
            d_ids, T, C->emb_mat.d_tiles, C->emb_mat.d_scales, C->emb_mat.d_pre_diag,
            C->d_soft_in, C->n_soft_in,
            C->vocab_size, C->d_model, C->emb_mat.bits, C->bf16_round, emb_dst
        );
        if (hc > 1) {
            int tot_hc = T * hc_D;
            k_hg_expand_hc<<<(tot_hc + 255) / 256, 256, 0, st>>>(C->d_u, C->d_x, T, D, hc);
        }
    } else {
        cudaMemcpyAsync(C->d_x, C->h_pipe_in, (size_t)T * (size_t)hc_D * sizeof(float), cudaMemcpyHostToDevice, st);
    }

    int lin_act = C->bf16_round ? 4 : 0;
    int save_t0 = (C->mtp.present && T == 2 && n_runs == 1) ? 1 : 0;

    for (int l = 0; l < C->n_layers; l++) {
        emit_single_hg_layer_ops(C, &C->layers[l], T, n_runs, slot_stride, d_slots, d_pos, d_runs, d_mrope_wave_pos3, save_t0, st);
    }

    if (C->mtp.present && C->mtp.d_prev_x_hc && T <= 2 && n_runs == 1) {
        cudaMemcpyAsync(C->mtp.d_prev_x_hc, C->d_x, (size_t)T * (size_t)hc_D * sizeof(float), cudaMemcpyDeviceToDevice, st);
    }

    if (!C->has_head) {
        cudaMemcpyAsync(C->h_pipe_out, C->d_x, (size_t)T * (size_t)hc_D * sizeof(float), cudaMemcpyDeviceToHost, st);
    } else if (n_out > 0) {
        emit_final_head_norm(C, d_out_rows, n_out, st);
        if (do_lm_mode >= 0) {
            hg_dev_matmul(C, &C->lm_mat, C->d_u, C->d_logits, n_out, lin_act, st);
            if (do_lm_mode == 1) {
                emit_hg_sample_or_argmax(C, n_out, C->d_sample_params, st);
                cudaMemcpyAsync(C->h_argmax_pin, C->d_argmax, (size_t)n_out * sizeof(int), cudaMemcpyDeviceToHost, st);
            }
        }
    }
}

/* ============================================================================================================
 * Qwen4 1-Layer Multi-Token Prediction (`MTP`) Forward & Lossless `T=2` Speculative Verification
 *   Executes official `Qwen4ExpMultiTokenPredictor` (`residual_linear_shared`: `pre_fc_norm_embedding` +
 *   `fc_embedding` + `pre_fc_norm_hidden`[8192] + stream-shared `fc_hidden` + unit-weight HC broadcast +
 *   1 QSA/256-Expert MoE layer + `mtp.hyper_connection_mixer` + shared `lm_head`).
 * ============================================================================================================ */

static void emit_hg_mtp_ops(
    hg_engine_gpu_ctx_t *C, const float *d_hid_src, int T_mtp, int slot_stride, int do_lm, cudaStream_t st
) {
    int D    = (int)C->d_model;
    int hc   = (C->hc_count > 1u) ? (int)C->hc_count : 1;
    int hc_D = hc * D;
    int *d_ids   = C->d_step_meta;
    int *d_slots = C->d_step_meta + T_mtp;
    int *d_pos   = C->d_step_meta + 2 * T_mtp;
    hg_slot_run_t *d_runs = reinterpret_cast<hg_slot_run_t *>(C->d_step_meta + 3 * T_mtp);
    size_t meta_ints = (size_t)(3 * T_mtp + 4);

    cudaMemcpyAsync(C->d_step_meta, C->h_step_pin, meta_ints * sizeof(int), cudaMemcpyHostToDevice, st);

    /* 1. Token embedding -> pre_fc_norm_embedding [2048] -> fc_embedding [2048, 2048] -> d_branch_o */
    k_hg_embed_generic<<<dim3(C->d_model >> 7, (unsigned int)T_mtp), 128, 0, st>>>(
        d_ids, T_mtp, C->emb_mat.d_tiles, C->emb_mat.d_scales, C->emb_mat.d_pre_diag,
        NULL, 0,
        C->vocab_size, C->d_model, C->emb_mat.bits, C->bf16_round, C->d_branch_o
    );
    k_hg_rmsnorm_generic<<<T_mtp, 256, 0, st>>>(
        C->d_branch_o, C->mtp.d_pre_fce, C->d_u, D, C->rms_eps, 0
    );
    hg_dev_matmul(C, &C->mtp.fce, C->d_u, C->d_branch_o, T_mtp, 0, st);

    /* 2. Backbone multi-stream hidden -> pre_fc_norm_hidden [8192] -> shared fc_hidden across 4*T_mtp streams -> d_x */
    k_hg_rmsnorm_generic<<<T_mtp, 256, 0, st>>>(
        d_hid_src, C->mtp.d_pre_fch, C->d_hc_normed, hc_D, C->rms_eps, 0
    );
    hg_dev_matmul(C, &C->mtp.fch, C->d_hc_normed, C->d_x, T_mtp * hc, 0, st);

    /* 3. `residual_linear_shared`: broadcast-add `e_proj` (`d_branch_o`) with unit weight to every HC stream */
    int tot_hc = T_mtp * hc_D;
    k_hg_hc_broadcast_add<<<(tot_hc + 255) / 256, 256, 0, st>>>(C->d_x, C->d_branch_o, T_mtp, hc, D);

    /* 4. MTP Layer 0 (QSA + 256-expert MoE + 4-stream Hyper-Connections) */
    emit_single_hg_layer_ops(C, &C->mtp.layer, T_mtp, 1, slot_stride, d_slots, d_pos, d_runs, NULL, 0, st);

    /* 5. Optional draft head on the last token (`T_mtp - 1`) -> `mtp.hyper_connection_mixer` -> shared `lm_head` */
    if (do_lm) {
        const float *last_x = C->d_x + (size_t)(T_mtp - 1) * (size_t)hc_D;
        emit_hc_mix_step(
            C, last_x, C->mtp.d_final_hc_norm, &C->mtp.final_hc_dn, &C->mtp.final_hc_up,
            NULL, C->d_u, NULL, 1, st
        );
        emit_conscience_residual_lora_if_present(C, 1, st);
        hg_dev_matmul(C, &C->lm_mat, C->d_u, C->d_logits, 1, C->bf16_round ? 4 : 0, st);
        emit_hg_sample_or_argmax(C, 1, NULL, st);
        cudaMemcpyAsync(C->h_argmax_pin, C->d_argmax, sizeof(int), cudaMemcpyDeviceToHost, st);
    }
}

static void launch_mtp_step_locked(
    hg_engine_gpu_ctx_t *C, const float *d_hid_src,
    const int *mtp_ids, int base_pos, int T_mtp, int slot_stride, int do_lm, cudaStream_t st
) {
    for (int t = 0; t < T_mtp; t++) {
        C->h_step_pin[t]             = mtp_ids[t];
        C->h_step_pin[T_mtp + t]     = 0;
        C->h_step_pin[2 * T_mtp + t] = base_pos + t;
    }
    hg_slot_run_t *mr = reinterpret_cast<hg_slot_run_t *>(C->h_step_pin + 3 * T_mtp);
    mr[0].slot = 0; mr[0].start_t = 0; mr[0].len = T_mtp; mr[0].first_pos = base_pos;
    C->max_pos_hint = base_pos + T_mtp - 1;

#ifndef __HIP_PLATFORM_AMD__
    int qsa_sparse = (C->d_qsa_sel_idx != NULL && C->max_pos_hint >= 32768) ? 1 : 0;
    if (C->use_cuda_graphs && do_lm == 1 && T_mtp <= 2 && d_hid_src == C->mtp.d_hid_in && !qsa_sparse) {
        int gi = T_mtp - 1;
        hg_graph_slot_t *gs = &C->mtp.graphs[gi];
        if (gs->ready && gs->slot_stride == slot_stride) {
            cudaGraphLaunch(gs->exec, st);
            return;
        }
        if (gs->ready && gs->slot_stride != slot_stride) {
            cudaGraphExecDestroy(gs->exec);
            cudaGraphDestroy(gs->graph);
            memset(gs, 0, sizeof(*gs));
        }
        gs->T = T_mtp; gs->n_runs = 1; gs->slot_stride = slot_stride; gs->qsa_mode = 0;
        if (!gs->warmup_done) {
            emit_hg_mtp_ops(C, d_hid_src, T_mtp, slot_stride, 1, st);
            gs->warmup_done = 1;
            return;
        }
        if (cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed) == cudaSuccess) {
            emit_hg_mtp_ops(C, d_hid_src, T_mtp, slot_stride, 1, st);
            if (cudaStreamEndCapture(st, &gs->graph) == cudaSuccess &&
                cudaGraphInstantiate(&gs->exec, gs->graph, NULL, NULL, 0) == cudaSuccess) {
                gs->ready = 1;
                cudaGraphLaunch(gs->exec, st);
                return;
            }
            cudaGetLastError();
            if (gs->graph) { cudaGraphDestroy(gs->graph); gs->graph = NULL; }
        } else {
            cudaGetLastError();
        }
    }
#endif
    emit_hg_mtp_ops(C, d_hid_src, T_mtp, slot_stride, do_lm, st);
    if (!do_lm) {
        /* Prevent caller loops from overwriting `C->h_step_pin` before async H2D reads complete! */
        cudaStreamSynchronize(st);
    }
}

static void restore_target_ver_t0_locked(hg_engine_gpu_ctx_t *C, cudaStream_t st) {
    for (int l = 0; l < C->n_layers; l++) {
        dev_hg_layer_t *L = &C->layers[l];
        if (L->d_rec_state && L->d_ver_rec_t0) {
            cudaMemcpyAsync(L->d_rec_state, L->d_ver_rec_t0, L->rec_elems_per_slot * sizeof(float), cudaMemcpyDeviceToDevice, st);
        }
        if (L->d_conv_hist && L->d_ver_conv_t0) {
            cudaMemcpyAsync(L->d_conv_hist, L->d_ver_conv_t0, L->conv_elems_per_slot * sizeof(float), cudaMemcpyDeviceToDevice, st);
        }
        if (L->d_ple_conv_hist && L->d_ver_ple_t0) {
            cudaMemcpyAsync(L->d_ple_conv_hist, L->d_ver_ple_t0, L->ple_hist_elems_per_slot * sizeof(float), cudaMemcpyDeviceToDevice, st);
        }
        if (L->d_qsa_tail && L->d_ver_qsa_tail_t0) {
            size_t tail_b = (size_t)L->qsa_compress_ratio * L->qsa_head_dim * sizeof(float);
            cudaMemcpyAsync(L->d_qsa_tail, L->d_ver_qsa_tail_t0, tail_b, cudaMemcpyDeviceToDevice, st);
        }
    }
}

static int hg_engine_gpu_step_wave_single_locked(
    hg_engine_gpu_ctx_t *C,
    const int *h_ids, const int *h_slots, const int *h_pos, const int *h_wave_mrope_pos3,
    int T, int slot_stride,
    const int *h_out_rows, int n_out, int *h_out_argmax, float *h_out_hidden, float *h_out_logits
) {
    cudaStream_t st = g_st[C->dev];
    uint32_t hc_mult = (C->hc_count > 1u) ? C->hc_count : 1u;
    size_t hc_D = (size_t)hc_mult * C->d_model;

    int any_soft = 0;
    for (int t = 0; t < T; t++) {
        if (h_ids[t] < 0) { any_soft = 1; break; }
    }

    const int *d_mrope_wave = NULL;
    if (h_wave_mrope_pos3 != NULL && C->d_mrope_pos3 != NULL) {
        cudaMemcpyAsync(C->d_mrope_pos3, h_wave_mrope_pos3, (size_t)T * 3u * sizeof(int), cudaMemcpyHostToDevice, st);
        d_mrope_wave = C->d_mrope_pos3;
    }

    /* Pre-check whether this wave is a contiguous single-run on slot 0 for MTP synchronization */
    int single_slot0_contig = (T > 0 && h_slots[0] == 0 && !any_soft);
    for (int t = 1; t < T && single_slot0_contig; t++) {
        if (h_slots[t] != 0 || h_pos[t] != h_pos[0] + t) single_slot0_contig = 0;
    }

    if (C->mtp.present && !C->in_mtp_verify) {
        if (!single_slot0_contig) {
            C->mtp.valid_len   = -1;
            C->mtp.pending_cnt = 0;
        } else {
            int base_p = h_pos[0];
            if (base_p == 0) {
                C->mtp.valid_len    = 0;
                C->mtp.pending_cnt  = 0;
                C->mtp.pending_tok0 = 0;
                if (C->mtp.layer.d_qsa_tail) {
                    cudaMemsetAsync(
                        C->mtp.layer.d_qsa_tail, 0,
                        (size_t)C->mtp.layer.qsa_compress_ratio * C->mtp.layer.qsa_head_dim * sizeof(float), st
                    );
                }
            } else if (C->mtp.pending_cnt == 1 && C->mtp.valid_len == base_p - 1) {
                cudaMemcpyAsync(C->mtp.d_hid_in, C->mtp.d_prev_x_hc, hc_D * sizeof(float), cudaMemcpyDeviceToDevice, st);
                launch_mtp_step_locked(C, C->mtp.d_hid_in, &h_ids[0], base_p - 1, 1, slot_stride, 0, st);
                C->mtp.valid_len   = base_p;
                C->mtp.pending_cnt = 0;
            } else if (C->mtp.pending_cnt == 2 && C->mtp.valid_len == base_p - 2) {
                int m_ids[2] = { C->mtp.pending_tok0, h_ids[0] };
                cudaMemcpyAsync(C->mtp.d_hid_in, C->mtp.d_prev_x_hc, 2u * hc_D * sizeof(float), cudaMemcpyDeviceToDevice, st);
                launch_mtp_step_locked(C, C->mtp.d_hid_in, m_ids, base_p - 2, 2, slot_stride, 0, st);
                C->mtp.valid_len   = base_p;
                C->mtp.pending_cnt = 0;
            } else if (C->mtp.valid_len != base_p) {
                C->mtp.valid_len   = -1;
                C->mtp.pending_cnt = 0;
            }
        }
    }

    memcpy(C->h_step_pin,         h_ids,   (size_t)T * sizeof(int));
    memcpy(C->h_step_pin + T,     h_slots, (size_t)T * sizeof(int));
    memcpy(C->h_step_pin + 2 * T, h_pos,   (size_t)T * sizeof(int));
    if (n_out > 0 && h_out_rows) {
        memcpy(C->h_step_pin + 3 * T, h_out_rows, (size_t)n_out * sizeof(int));
    }

    int max_p = 0;
    for (int t = 0; t < T; t++) {
        if (h_pos[t] > max_p) max_p = h_pos[t];
        if (h_slots[t] != 0) { C->multi_slot_dirty = 1; C->sess_kv_dirty = 1; }
        if (C->snap_len > 0 && h_slots[t] == 0 && h_pos[t] < C->snap_len) C->multi_slot_dirty = 1;
        if (C->sess_snap_len > 0 && h_slots[t] == 0 && h_pos[t] < C->sess_snap_len) C->sess_kv_dirty = 1;
    }
    C->max_pos_hint = max_p;
    if (C->any_ple_in_stage && C->ple_lookup_cb && C->h_ple_pin) {
        C->ple_lookup_cb(C->ple_user_ctx, h_ids, h_slots, h_pos, T, C->h_ple_pin);
    }

    hg_slot_run_t *h_runs = reinterpret_cast<hg_slot_run_t *>(C->h_step_pin + 3 * T + n_out);
    int n_runs = 0, t_cur = 0;
    while (t_cur < T) {
        int s = h_slots[t_cur], p0 = h_pos[t_cur], ln = 1;
        while (t_cur + ln < T && h_slots[t_cur + ln] == s && h_pos[t_cur + ln] == p0 + ln) ln++;
        for (int rj = 0; rj < n_runs; rj++) {
            if (h_runs[rj].slot == s) return 0;
        }
        h_runs[n_runs].slot = s; h_runs[n_runs].start_t = t_cur; h_runs[n_runs].len = ln; h_runs[n_runs].first_pos = p0;
        n_runs++; t_cur += ln;
    }

    int do_lm_mode = (C->has_head && h_out_argmax != NULL && n_out > 0) ? 1 : ((C->has_head && h_out_logits != NULL && n_out > 0) ? 0 : -1);
    if (C->has_head && C->h_sample_pin) {
        if (do_lm_mode == 1 && C->has_pending_sample) {
            *C->h_sample_pin = C->next_sample;
            C->next_sample.temperature = 0.0f;
            C->next_sample.top_p       = 1.0f;
            C->next_sample.rng_seed    = 0ULL;
            C->has_pending_sample      = 0;
        } else if (!C->in_mtp_verify) {
            C->h_sample_pin->temperature = 0.0f;
            C->h_sample_pin->top_p       = 1.0f;
            C->h_sample_pin->rng_seed    = 0ULL;
        }
    }

    int used_graph = 0;

#ifndef __HIP_PLATFORM_AMD__
    int qsa_sparse_active = ((C->d_qsa_sel_idx != NULL && max_p >= 32768) ? 1 : 0) | (C->in_mtp_verify ? 2 : 0);
    int can_graph = C->use_cuda_graphs && !any_soft && (d_mrope_wave == NULL) && (n_runs == T || n_runs == 1) && T <= (int)C->out_cap &&
                    ((!C->has_head && n_out == 0) || (C->has_head && do_lm_mode == 1 && !h_out_hidden && !h_out_logits && T == n_out));
    if (can_graph) {
        hg_graph_slot_t *gs = NULL;
        int free_i = -1;
        for (int i = 0; i < 8; i++) {
            if ((C->graphs[i].ready || C->graphs[i].warmup_done) &&
                C->graphs[i].T == T && C->graphs[i].n_runs == n_runs &&
                C->graphs[i].slot_stride == slot_stride && C->graphs[i].qsa_mode == qsa_sparse_active) {
                gs = &C->graphs[i]; break;
            }
            if (free_i < 0 && !C->graphs[i].ready && !C->graphs[i].warmup_done) free_i = i;
        }
        if (!gs && free_i >= 0) {
            gs = &C->graphs[free_i];
            gs->T = T; gs->n_runs = n_runs; gs->slot_stride = slot_stride; gs->qsa_mode = qsa_sparse_active;
        }
        if (gs) {
            int g_lm = C->has_head ? 1 : -1;
            if (gs->ready) {
                cudaGraphLaunch(gs->exec, st);
                used_graph = 1;
            } else if (!gs->warmup_done) {
                emit_hg_engine_slotted_ops(C, T, n_runs, slot_stride, n_out, g_lm, NULL, st);
                gs->warmup_done = 1;
                used_graph = 1;
            } else {
                if (cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed) == cudaSuccess) {
                    emit_hg_engine_slotted_ops(C, T, n_runs, slot_stride, n_out, g_lm, NULL, st);
                    if (cudaStreamEndCapture(st, &gs->graph) == cudaSuccess &&
                        cudaGraphInstantiate(&gs->exec, gs->graph, NULL, NULL, 0) == cudaSuccess) {
                        gs->ready = 1;
                        cudaGraphLaunch(gs->exec, st);
                        used_graph = 1;
                    } else {
                        cudaGetLastError();
                        if (gs->graph) { cudaGraphDestroy(gs->graph); gs->graph = NULL; }
                    }
                } else {
                    cudaGetLastError();
                }
            }
        }
    }
#endif

    if (!used_graph) {
        emit_hg_engine_slotted_ops(C, T, n_runs, slot_stride, n_out, do_lm_mode, d_mrope_wave, st);
        if (C->has_head && h_out_hidden && n_out > 0) {
            cudaMemcpyAsync(h_out_hidden, C->d_u, (size_t)n_out * C->d_model * sizeof(float), cudaMemcpyDeviceToHost, st);
        }
        if (C->has_head && h_out_logits && n_out > 0) {
            cudaMemcpyAsync(h_out_logits, C->d_logits, (size_t)n_out * C->vocab_size * sizeof(float), cudaMemcpyDeviceToHost, st);
        }
    }

    /* Post-wave MTP state advancement on prefill / solo feeds */
    if (C->mtp.present && !C->in_mtp_verify && single_slot0_contig && C->mtp.valid_len == h_pos[0]) {
        if (T == 1) {
            /* `C->mtp.d_prev_x_hc[0]` already received `C->d_x[0]` inside `emit_hg_engine_slotted_ops` */
            C->mtp.pending_cnt  = 1;
            C->mtp.pending_tok0 = 0;
        } else if (T == 2) {
            /* `C->mtp.d_prev_x_hc[0..1]` received `C->d_x[0..1]`; advance row 0 and keep row 1 pending */
            cudaMemcpyAsync(C->mtp.d_hid_in, C->mtp.d_prev_x_hc, hc_D * sizeof(float), cudaMemcpyDeviceToDevice, st);
            launch_mtp_step_locked(C, C->mtp.d_hid_in, &h_ids[1], h_pos[0], 1, slot_stride, 0, st);
            cudaMemcpyAsync(C->mtp.d_prev_x_hc, C->mtp.d_prev_x_hc + hc_D, hc_D * sizeof(float), cudaMemcpyDeviceToDevice, st);
            C->mtp.valid_len    = h_pos[0] + 1;
            C->mtp.pending_cnt  = 1;
            C->mtp.pending_tok0 = 0;
        } else {
            /* T > 2 prefill: save last row `d_x[T-1]` first, then advance MTP on `0..T-2` in slices <= 64 */
            cudaMemcpyAsync(
                C->mtp.d_prev_x_hc, C->d_x + (size_t)(T - 1) * hc_D,
                hc_D * sizeof(float), cudaMemcpyDeviceToDevice, st
            );
            int m_tot = T - 1;
            int max_slice = (int)(C->tok_cap / hc_mult);
            if (max_slice < 1) max_slice = 1;
            if (max_slice > 64) max_slice = 64;
            /* Copy `d_x[0..m_tot-1]` through `d_hc_up_out` (`tok_cap * hc_D`) so `d_x` can be reused inside MTP! */
            cudaMemcpyAsync(C->d_hc_up_out, C->d_x, (size_t)m_tot * hc_D * sizeof(float), cudaMemcpyDeviceToDevice, st);
            for (int m_off = 0; m_off < m_tot; m_off += max_slice) {
                int m_cur = (m_off + max_slice <= m_tot) ? max_slice : (m_tot - m_off);
                launch_mtp_step_locked(
                    C, C->d_hc_up_out + (size_t)m_off * hc_D,
                    h_ids + m_off + 1, h_pos[0] + m_off, m_cur, slot_stride, 0, st
                );
            }
            C->mtp.valid_len    = h_pos[0] + m_tot;
            C->mtp.pending_cnt  = 1;
            C->mtp.pending_tok0 = 0;
        }
    }

    if (cudaGetLastError() != cudaSuccess || cudaStreamSynchronize(st) != cudaSuccess) {
        cudaGetLastError();
        return 0;
    }
    if (C->has_head && do_lm_mode == 1) {
        memcpy(h_out_argmax, C->h_argmax_pin, (size_t)n_out * sizeof(int));
    }
    return 1;
}

static int hg_engine_gpu_step_wave_single(
    hg_engine_gpu_ctx_t *C,
    const int *h_ids, const int *h_slots, const int *h_pos, const int *h_wave_mrope_pos3,
    int T, int slot_stride,
    const int *h_out_rows, int n_out, int *h_out_argmax, float *h_out_hidden, float *h_out_logits
) {
    int dev = C->dev;
    pthread_mutex_lock(&g_dev_mu[dev]);
    cudaSetDevice(dev);
    int ok = hg_engine_gpu_step_wave_single_locked(
        C, h_ids, h_slots, h_pos, h_wave_mrope_pos3, T, slot_stride, h_out_rows, n_out, h_out_argmax, h_out_hidden, h_out_logits
    );
    pthread_mutex_unlock(&g_dev_mu[dev]);
    return ok;
}

static int hg_engine_gpu_step_wave(
    hg_engine_gpu_ctx_t *C,
    const int *h_ids, const int *h_slots, const int *h_pos, const int *h_wave_mrope_pos3,
    int T, int slot_stride,
    const int *h_out_rows, int n_out, int *h_out_argmax, float *h_out_hidden, float *h_out_logits
) {
    if (C->n_stages <= 1) {
        return hg_engine_gpu_step_wave_single(C, h_ids, h_slots, h_pos, h_wave_mrope_pos3, T, slot_stride, h_out_rows, n_out, h_out_argmax, h_out_hidden, h_out_logits);
    }
    size_t hc_mult = (C->hc_count > 1u) ? (size_t)C->hc_count : 1u;
    size_t act_b = (size_t)T * hc_mult * (size_t)C->d_model * sizeof(float);
    for (int s = 0; s < C->n_stages; s++) {
        hg_engine_gpu_ctx_t * stg = C->stages[s];
        if (s > 0) {
            memcpy(stg->h_pipe_in, C->stages[s - 1]->h_pipe_out, act_b);
        }
        int is_last = (s == C->n_stages - 1) ? 1 : 0;
        if (!hg_engine_gpu_step_wave_single(
                stg, h_ids, h_slots, h_pos, h_wave_mrope_pos3, T, slot_stride,
                is_last ? h_out_rows : NULL, is_last ? n_out : 0,
                is_last ? h_out_argmax : NULL, is_last ? h_out_hidden : NULL, is_last ? h_out_logits : NULL)) {
            return 0;
        }
    }
    return 1;
}

extern "C" int hg_engine_gpu_step_slotted(
    void *raw_ctx,
    const int *h_ids, const int *h_slots, const int *h_pos, int T, int slot_stride,
    const int *h_out_rows, int n_out, int *h_out_argmax, float *h_out_hidden, float *h_out_logits
) {
    hg_engine_gpu_ctx_t *C = (hg_engine_gpu_ctx_t *)raw_ctx;
    if (!C || !C->active || !h_ids || !h_slots || !h_pos || T <= 0 || slot_stride <= 0) return 0;
    if (n_out < 0 || (n_out > 0 && !h_out_rows)) return 0;

    const int *mrope_all = (C->h_mrope_user_pos3 != NULL && C->h_mrope_user_len == T) ? C->h_mrope_user_pos3 : NULL;
    C->h_mrope_user_len = 0; /* one-shot per prefill call */

    int chunk = (int)C->tok_cap;
    int ocap  = (int)C->out_cap;
    if (T <= chunk && n_out <= ocap) {
        return hg_engine_gpu_step_wave(C, h_ids, h_slots, h_pos, mrope_all, T, slot_stride, h_out_rows, n_out, h_out_argmax, h_out_hidden, h_out_logits);
    }

    int alloc_o = ocap > 0 ? ocap : 1;
    int *sub_rows = (n_out > 0) ? (int *)malloc((size_t)alloc_o * sizeof(int)) : NULL;
    int *sub_map  = (n_out > 0) ? (int *)malloc((size_t)alloc_o * sizeof(int)) : NULL;
    int *sub_arg  = (n_out > 0 && h_out_argmax) ? (int *)malloc((size_t)alloc_o * sizeof(int)) : NULL;
    float *sub_hd = (n_out > 0 && h_out_hidden) ? (float *)malloc((size_t)alloc_o * C->d_model * sizeof(float)) : NULL;
    float *sub_lg = (n_out > 0 && h_out_logits) ? (float *)malloc((size_t)alloc_o * C->vocab_size * sizeof(float)) : NULL;
    if ((n_out > 0 && (!sub_rows || !sub_map)) ||
        (n_out > 0 && h_out_argmax && !sub_arg) ||
        (n_out > 0 && h_out_hidden && !sub_hd) ||
        (n_out > 0 && h_out_logits && !sub_lg)) {
        free(sub_rows); free(sub_map); free(sub_arg); free(sub_hd); free(sub_lg);
        return 0;
    }

    for (int off = 0; off < T; off += chunk) {
        int cur = (off + chunk <= T) ? chunk : (T - off);
        const int *mrope_sub = mrope_all ? (mrope_all + 3 * off) : NULL;
        if (n_out <= 0) {
            if (!hg_engine_gpu_step_wave(C, h_ids + off, h_slots + off, h_pos + off, mrope_sub, cur, slot_stride, NULL, 0, NULL, NULL, NULL)) {
                free(sub_rows); free(sub_map); free(sub_arg); free(sub_hd); free(sub_lg);
                return 0;
            }
            continue;
        }
        int u_cursor = 0;
        int wave_ran = 0;
        while (u_cursor < n_out) {
            int cnt = 0;
            while (u_cursor < n_out && cnt < ocap) {
                int r = h_out_rows[u_cursor];
                if (r >= off && r < off + cur) {
                    sub_rows[cnt] = r - off;
                    sub_map[cnt]  = u_cursor;
                    cnt++;
                }
                u_cursor++;
            }
            if (cnt == 0) {
                if (!wave_ran && u_cursor >= n_out) {
                    if (!hg_engine_gpu_step_wave(C, h_ids + off, h_slots + off, h_pos + off, mrope_sub, cur, slot_stride, NULL, 0, NULL, NULL, NULL)) {
                        free(sub_rows); free(sub_map); free(sub_arg); free(sub_hd); free(sub_lg);
                        return 0;
                    }
                    wave_ran = 1;
                }
                break;
            }
            if (!wave_ran) {
                if (!hg_engine_gpu_step_wave(C, h_ids + off, h_slots + off, h_pos + off, mrope_sub, cur, slot_stride,
                                             sub_rows, cnt, sub_arg, sub_hd, sub_lg)) {
                    free(sub_rows); free(sub_map); free(sub_arg); free(sub_hd); free(sub_lg);
                    return 0;
                }
                wave_ran = 1;
            } else {
                hg_engine_gpu_ctx_t *H = (C->n_stages > 1) ? C->stages[C->n_stages - 1] : C;
                int dev = H->dev;
                pthread_mutex_lock(&g_dev_mu[dev]);
                cudaSetDevice(dev);
                cudaStream_t st = g_st[dev];
                memcpy(H->h_step_pin, sub_rows, (size_t)cnt * sizeof(int));
                cudaMemcpyAsync(H->d_step_meta, H->h_step_pin, (size_t)cnt * sizeof(int), cudaMemcpyHostToDevice, st);
                emit_final_head_norm(H, H->d_step_meta, cnt, st);
                if (sub_hd) {
                    cudaMemcpyAsync(sub_hd, H->d_u, (size_t)cnt * H->d_model * sizeof(float), cudaMemcpyDeviceToHost, st);
                }
                if (sub_arg || sub_lg) {
                    hg_dev_matmul(H, &H->lm_mat, H->d_u, H->d_logits, cnt, H->bf16_round ? 4 : 0, st);
                    if (sub_arg) {
                        if (H->h_sample_pin && H->d_sample_params) {
                            if (H->has_pending_sample) {
                                *H->h_sample_pin = H->next_sample;
                                H->next_sample.temperature = 0.0f;
                                H->next_sample.top_p       = 1.0f;
                                H->next_sample.rng_seed    = 0ULL;
                                H->has_pending_sample      = 0;
                            } else {
                                H->h_sample_pin->temperature = 0.0f;
                                H->h_sample_pin->top_p       = 1.0f;
                                H->h_sample_pin->rng_seed    = 0ULL;
                            }
                            cudaMemcpyAsync(H->d_sample_params, H->h_sample_pin, sizeof(hg_sample_params_t), cudaMemcpyHostToDevice, st);
                        }
                        emit_hg_sample_or_argmax(H, cnt, H->d_sample_params, st);
                        cudaMemcpyAsync(H->h_argmax_pin, H->d_argmax, (size_t)cnt * sizeof(int), cudaMemcpyDeviceToHost, st);
                    }
                    if (sub_lg) {
                        cudaMemcpyAsync(sub_lg, H->d_logits, (size_t)cnt * H->vocab_size * sizeof(float), cudaMemcpyDeviceToHost, st);
                    }
                }
                cudaStreamSynchronize(st);
                if (sub_arg) memcpy(sub_arg, H->h_argmax_pin, (size_t)cnt * sizeof(int));
                pthread_mutex_unlock(&g_dev_mu[dev]);
            }
            for (int j = 0; j < cnt; j++) {
                int u = sub_map[j];
                if (h_out_argmax) h_out_argmax[u] = sub_arg[j];
                if (h_out_hidden) memcpy(h_out_hidden + (size_t)u * C->d_model, sub_hd + (size_t)j * C->d_model, C->d_model * sizeof(float));
                if (h_out_logits) memcpy(h_out_logits + (size_t)u * C->vocab_size, sub_lg + (size_t)j * C->vocab_size, C->vocab_size * sizeof(float));
            }
        }
    }
    free(sub_rows); free(sub_map); free(sub_arg); free(sub_hd); free(sub_lg);
    return 1;
}

extern "C" int hg_engine_gpu_set_sample_params(
    void *raw_ctx, float temperature, float top_p, uint64_t seed
) {
    hg_engine_gpu_ctx_t *C = (hg_engine_gpu_ctx_t *)raw_ctx;
    if (!C || !C->active) return 0;
    hg_engine_gpu_ctx_t *H = (C->n_stages > 1) ? C->stages[C->n_stages - 1] : C;
    if (!H || !H->has_head || !H->d_sample_params || !H->h_sample_pin) return 0;
    int dev = H->dev;
    pthread_mutex_lock(&g_dev_mu[dev]);
    H->next_sample.temperature = temperature;
    H->next_sample.top_p       = top_p;
    H->next_sample.rng_seed    = seed;
    H->has_pending_sample      = 1;
    pthread_mutex_unlock(&g_dev_mu[dev]);
    return 1;
}

extern "C" int hg_engine_gpu_set_soft_inputs(
    void *raw_ctx, const float *h_soft, int n_soft
) {
    hg_engine_gpu_ctx_t *C = (hg_engine_gpu_ctx_t *)raw_ctx;
    if (!C || !C->active || n_soft < 0 || n_soft > 4096) return 0;
    hg_engine_gpu_ctx_t *E = (C->n_stages > 1) ? C->stages[0] : C;
    if (!E || !E->has_emb || !E->d_soft_in) return 0;
    int dev = E->dev;
    pthread_mutex_lock(&g_dev_mu[dev]);
    cudaSetDevice(dev);
    cudaStream_t st = g_st[dev];
    if (n_soft > 0 && h_soft != NULL) {
        size_t nb = (size_t)n_soft * (size_t)E->d_model * sizeof(float);
        if (cudaMemcpyAsync(E->d_soft_in, h_soft, nb, cudaMemcpyHostToDevice, st) != cudaSuccess ||
            cudaStreamSynchronize(st) != cudaSuccess) {
            cudaGetLastError();
            pthread_mutex_unlock(&g_dev_mu[dev]);
            return 0;
        }
    }
    E->n_soft_in = n_soft;
    pthread_mutex_unlock(&g_dev_mu[dev]);
    return 1;
}

extern "C" int hg_engine_gpu_set_mrope_pos3(
    void *raw_ctx, const int *h_pos3, int n_tokens, int slot0_rope_delta
) {
    hg_engine_gpu_ctx_t *C = (hg_engine_gpu_ctx_t *)raw_ctx;
    if (!C || !C->active || n_tokens < 0) return 0;
    free(C->h_mrope_user_pos3);
    C->h_mrope_user_pos3 = NULL;
    C->h_mrope_user_len  = 0;
    if (h_pos3 != NULL && n_tokens > 0) {
        size_t nb = (size_t)n_tokens * 3u * sizeof(int);
        C->h_mrope_user_pos3 = (int *)malloc(nb);
        if (!C->h_mrope_user_pos3) return 0;
        memcpy(C->h_mrope_user_pos3, h_pos3, nb);
        C->h_mrope_user_len = n_tokens;
    }
    int n_stg = (C->n_stages > 1) ? C->n_stages : 1;
    C->sess_kv_dirty = 1;
    for (int s = 0; s < n_stg; s++) {
        hg_engine_gpu_ctx_t *stg = (C->n_stages > 1) ? C->stages[s] : C;
        if (!stg) continue;
        stg->sess_kv_dirty = 1;
        if (!stg->d_slot_rope_delta) continue;
        int dev = stg->dev;
        pthread_mutex_lock(&g_dev_mu[dev]);
        cudaSetDevice(dev);
        cudaMemcpyAsync(stg->d_slot_rope_delta, &slot0_rope_delta, sizeof(int), cudaMemcpyHostToDevice, g_st[dev]);
        cudaStreamSynchronize(g_st[dev]);
        pthread_mutex_unlock(&g_dev_mu[dev]);
    }
    return 1;
}

extern "C" int hg_engine_gpu_get_last_hidden(
    void *raw_ctx, float *h_out_hidden
) {
    hg_engine_gpu_ctx_t *C = (hg_engine_gpu_ctx_t *)raw_ctx;
    if (!C || !C->active || !h_out_hidden) return 0;
    hg_engine_gpu_ctx_t *H = (C->n_stages > 1) ? C->stages[C->n_stages - 1] : C;
    if (!H || !H->has_head || !H->d_l39_last) return 0;
    int dev = H->dev;
    pthread_mutex_lock(&g_dev_mu[dev]);
    cudaSetDevice(dev);
    cudaStream_t st = g_st[dev];
    cudaMemcpyAsync(h_out_hidden, H->d_l39_last, (size_t)H->d_model * sizeof(float), cudaMemcpyDeviceToHost, st);
    int ok = (cudaStreamSynchronize(st) == cudaSuccess) ? 1 : 0;
    if (!ok) cudaGetLastError();
    pthread_mutex_unlock(&g_dev_mu[dev]);
    return ok;
}

extern "C" int hg_engine_gpu_reload_conscience_lora(
    void *raw_ctx, const char *clv_bin, float *out_scale
) {
    hg_engine_gpu_ctx_t *C = (hg_engine_gpu_ctx_t *)raw_ctx;
    if (!C || !C->active || !clv_bin || !clv_bin[0]) return 0;
    hg_engine_gpu_ctx_t *H = (C->n_stages > 1) ? C->stages[C->n_stages - 1] : C;
    if (!H || !H->has_head || H->d_model > 4096u) return 0;

    FILE *cfp = fopen(clv_bin, "rb");
    if (!cfp) return 0;
    uint32_t D = H->d_model;
    uint32_t hdr[3] = {0, 0, 0};
    float raw_gate = 0.0f;
    if (fread(hdr, sizeof(uint32_t), 3, cfp) != 3 ||
        fread(&raw_gate, sizeof(float), 1, cfp) != 1 ||
        hdr[0] != 0x434C5631u || hdr[1] != D || hdr[2] < 1u || hdr[2] > 64u) {
        fclose(cfp);
        return 0;
    }
    uint32_t rk = hdr[2];
    size_t n_floats = (size_t)2u * D + (size_t)2u * rk * D;
    float *h_buf = (float *)malloc(n_floats * sizeof(float));
    if (!h_buf || fread(h_buf, sizeof(float), n_floats, cfp) != n_floats) {
        if (h_buf) free(h_buf);
        fclose(cfp);
        return 0;
    }
    fclose(cfp);

    int dev = H->dev;
    pthread_mutex_lock(&g_dev_mu[dev]);
    cudaSetDevice(dev);
    cudaStreamSynchronize(g_st[dev]);

    if ((int)rk != H->conscience_rank) {
        if (H->d_conscience_a) { cudaFree(H->d_conscience_a); H->d_conscience_a = NULL; }
        if (H->d_conscience_b) { cudaFree(H->d_conscience_b); H->d_conscience_b = NULL; }
    }
    if (!H->d_conscience_ln_w) (void)cudaMalloc((void **)&H->d_conscience_ln_w, (size_t)D * sizeof(float));
    if (!H->d_conscience_ln_b) (void)cudaMalloc((void **)&H->d_conscience_ln_b, (size_t)D * sizeof(float));
    if (!H->d_conscience_a)    (void)cudaMalloc((void **)&H->d_conscience_a, (size_t)rk * D * sizeof(float));
    if (!H->d_conscience_b)    (void)cudaMalloc((void **)&H->d_conscience_b, (size_t)D * rk * sizeof(float));

    int ok = 0;
    if (H->d_conscience_ln_w && H->d_conscience_ln_b && H->d_conscience_a && H->d_conscience_b) {
        const float *p_lnw = h_buf;
        const float *p_lnb = p_lnw + D;
        const float *p_a   = p_lnb + D;
        const float *p_b   = p_a + (size_t)rk * D;
        if (cudaMemcpy(H->d_conscience_ln_w, p_lnw, (size_t)D * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
            cudaMemcpy(H->d_conscience_ln_b, p_lnb, (size_t)D * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
            cudaMemcpy(H->d_conscience_a, p_a, (size_t)rk * D * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
            cudaMemcpy(H->d_conscience_b, p_b, (size_t)D * rk * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess) {
            H->conscience_rank     = (int)rk;
            H->conscience_scale    = tanhf(raw_gate);
            H->has_conscience_lora = 1;
#ifndef __HIP_PLATFORM_AMD__
            /* Invalidate captured decode CUDA Graphs so updated conscience_scale is recaptured immediately */
            for (int g = 0; g < 8; g++) {
                if (H->graphs[g].exec)  { cudaGraphExecDestroy(H->graphs[g].exec); H->graphs[g].exec = NULL; }
                if (H->graphs[g].graph) { cudaGraphDestroy(H->graphs[g].graph); H->graphs[g].graph = NULL; }
                H->graphs[g].ready       = 0;
                H->graphs[g].warmup_done = 0;
            }
#endif
            if (out_scale) *out_scale = H->conscience_scale;
            fprintf(stderr,
                "[hg-cuda] Hot-reloaded Conscience Residual LoRA (gpu=%d, rank=%u, scale=%.5f) from %s\n",
                dev, rk, H->conscience_scale, clv_bin);
            ok = 1;
        } else {
            cudaGetLastError();
        }
    }
    free(h_buf);
    pthread_mutex_unlock(&g_dev_mu[dev]);
    return ok;
}

extern "C" int hg_engine_gpu_init_mtp(
    void *raw_ctx, const hg_mtp_desc_t *mtp_desc, size_t min_free_vram_bytes
) {
    hg_engine_gpu_ctx_t *C = (hg_engine_gpu_ctx_t *)raw_ctx;
    if (!C || !C->active || C->n_stages > 1 || !C->has_emb || !C->has_head || !mtp_desc) return 0;
    if (C->mtp.present) return 1;

    int dev = C->dev;
    pthread_mutex_lock(&g_dev_mu[dev]);
    cudaSetDevice(dev);

    size_t free_b = 0, tot_b = 0;
    if (cudaMemGetInfo(&free_b, &tot_b) != cudaSuccess) {
        cudaGetLastError();
        pthread_mutex_unlock(&g_dev_mu[dev]);
        return 0;
    }

    const hg_layer_desc_t *SL = &mtp_desc->layer;
    size_t exp_b = (SL->ffn_kind == HG_FFN_MOE) ? ((size_t)SL->n_experts_stored * (size_t)SL->exp_stride) : 0u;
    size_t kv_dim = (size_t)SL->n_kv_heads * (size_t)SL->head_dim;
    size_t kv_b   = (size_t)C->max_seq * kv_dim * sizeof(uint16_t) * 2u;
    size_t ver_b  = 0u;
    for (int l = 0; l < C->n_layers; l++) {
        ver_b += C->layers[l].rec_elems_per_slot * sizeof(float);
        ver_b += C->layers[l].conv_elems_per_slot * sizeof(float);
        ver_b += C->layers[l].ple_hist_elems_per_slot * sizeof(float);
    }
    size_t est_need = exp_b + kv_b + ver_b + ((size_t)96 << 20);
    size_t req_floor = min_free_vram_bytes > est_need ? min_free_vram_bytes : est_need;
    if (free_b < req_floor) {
        pthread_mutex_unlock(&g_dev_mu[dev]);
        return 0;
    }

    destroy_hg_graphs_locked(C);
    uint32_t D = C->d_model;
    uint32_t hc_mult = (C->hc_count > 1u) ? C->hc_count : 1u;
    size_t hc_D = (size_t)hc_mult * D;
    dev_hg_layer_t *DL = &C->mtp.layer;
    memset(&C->mtp, 0, sizeof(C->mtp));

    DL->seq_kind = SL->seq_kind;
    DL->ffn_kind = SL->ffn_kind;
    DL->n_heads       = SL->n_heads;
    DL->n_kv_heads    = SL->n_kv_heads;
    DL->head_dim      = SL->head_dim;
    DL->rot_dim       = SL->rot_dim;
    DL->has_attn_gate = SL->has_attn_gate;
    DL->attn_scale    = SL->attn_scale;

    int ok = 1;
    if (!upload_f32_1d(mtp_desc->pre_fc_norm_emb, D, &C->mtp.d_pre_fce) ||
        !upload_f32_1d(mtp_desc->pre_fc_norm_hid, hc_D, &C->mtp.d_pre_fch) ||
        !upload_hg_dev_mat(C, &mtp_desc->fc_emb, &C->mtp.fce) ||
        !upload_hg_dev_mat(C, &mtp_desc->fc_hid, &C->mtp.fch) ||
        !upload_f32_1d(mtp_desc->final_hc_norm, hc_D, &C->mtp.d_final_hc_norm) ||
        !upload_hg_dev_mat(C, &mtp_desc->final_hc_dn, &C->mtp.final_hc_dn) ||
        !upload_hg_dev_mat(C, &mtp_desc->final_hc_up, &C->mtp.final_hc_up) ||
        cudaMalloc(&C->mtp.d_prev_x_hc, 2u * hc_D * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&C->mtp.d_hid_in, 2u * hc_D * sizeof(float)) != cudaSuccess) {
        ok = 0;
    }
    if (ok && C->hc_count > 1u) {
        if (!upload_f32_1d(SL->attn_hc_norm, hc_D, &DL->d_attn_hc_norm) ||
            !upload_f32_1d(SL->attn_hc_inj, (size_t)C->hc_count * hc_D, &DL->d_attn_hc_inj) ||
            !upload_hg_dev_mat(C, &SL->attn_hc_dn, &DL->attn_hc_dn) ||
            !upload_hg_dev_mat(C, &SL->attn_hc_up, &DL->attn_hc_up) ||
            !upload_f32_1d(SL->mlp_hc_norm, hc_D, &DL->d_mlp_hc_norm) ||
            !upload_f32_1d(SL->mlp_hc_inj, (size_t)C->hc_count * hc_D, &DL->d_mlp_hc_inj) ||
            !upload_hg_dev_mat(C, &SL->mlp_hc_dn, &DL->mlp_hc_dn) ||
            !upload_hg_dev_mat(C, &SL->mlp_hc_up, &DL->mlp_hc_up)) {
            ok = 0;
        }
    }
    if (ok && SL->seq_kind == HG_SEQ_GQA) {
        size_t single_kv_b = (size_t)C->max_seq * kv_dim * sizeof(uint16_t);
        if (!upload_f32_1d(SL->qn, SL->head_dim, &DL->d_qn) ||
            !upload_f32_1d(SL->kn, SL->head_dim, &DL->d_kn) ||
            !upload_hg_dev_mat(C, &SL->q, &DL->q) ||
            !upload_hg_dev_mat(C, &SL->k, &DL->k) ||
            !upload_hg_dev_mat(C, &SL->v, &DL->v) ||
            !upload_hg_dev_mat(C, &SL->o, &DL->o) ||
            cudaMalloc(&DL->d_k_cache, single_kv_b) != cudaSuccess ||
            cudaMalloc(&DL->d_v_cache, single_kv_b) != cudaSuccess) {
            ok = 0;
        }
    }
    if (ok && SL->has_qsa_indexer) {
        DL->has_qsa_indexer    = 1;
        DL->qsa_n_heads        = SL->qsa_n_heads > 0u ? SL->qsa_n_heads : 4u;
        DL->qsa_head_dim       = SL->qsa_head_dim > 0u ? SL->qsa_head_dim : 128u;
        DL->qsa_budget         = SL->qsa_budget > 0u ? SL->qsa_budget : 2048u;
        DL->qsa_compress_ratio = SL->qsa_compress_ratio > 0u ? SL->qsa_compress_ratio : 4u;
        DL->qsa_max_groups     = ((uint32_t)C->max_seq + DL->qsa_compress_ratio - 1u) / DL->qsa_compress_ratio;
        size_t tail_b = (size_t)DL->qsa_compress_ratio * DL->qsa_head_dim * sizeof(float);
        size_t comp_b = (size_t)DL->qsa_max_groups * DL->qsa_head_dim * sizeof(uint16_t);
        if (!upload_f32_1d(SL->qsa_qn, DL->qsa_head_dim, &DL->d_qsa_qn) ||
            !upload_f32_1d(SL->qsa_kn, DL->qsa_head_dim, &DL->d_qsa_kn) ||
            !upload_hg_dev_mat(C, &SL->qsa_qk_proj, &DL->qsa_qk_proj) ||
            cudaMalloc(&DL->d_qsa_tail, tail_b) != cudaSuccess ||
            cudaMalloc(&DL->d_qsa_k_comp, comp_b) != cudaSuccess) {
            ok = 0;
        } else {
            cudaMemset(DL->d_qsa_tail, 0, tail_b);
        }
    }
    if (ok && SL->ffn_kind == HG_FFN_MOE) {
        DL->n_experts_routed = SL->n_experts_routed;
        DL->n_experts_stored = SL->n_experts_stored;
        DL->top_k            = SL->top_k;
        DL->moe_in_dim       = SL->moe_in_dim;
        DL->moe_ffn_dim      = SL->moe_ffn_dim;
        DL->shared_ffn_dim   = SL->shared_ffn_dim;
        DL->exp_stride       = SL->exp_stride;
        DL->up_tiles_off     = SL->up_tiles_off;
        DL->dn_blob_off      = SL->dn_blob_off;
        DL->router_mode      = SL->router_mode;
        DL->up_act_mode      = SL->up_act_mode;
        DL->sh_act_mode      = SL->sh_act_mode;
        DL->bf16_round       = SL->bf16_round;
        DL->has_latent_proj  = SL->has_latent_proj;
        DL->routed_scale     = SL->routed_scale > 0.0f ? SL->routed_scale : 1.0f;
        if (!upload_f32_1d(SL->gate_w, (size_t)SL->n_experts_routed * D, &DL->d_gate_w) ||
            !upload_f32_1d(SL->gate_b, SL->n_experts_routed, &DL->d_gate_b) ||
            !upload_f32_1d(SL->sh_g, D, &DL->d_sh_g) ||
            !upload_f32_1d(SL->pre_diag_up, SL->moe_in_dim, &DL->d_pre_diag_up) ||
            !upload_hg_dev_mat(C, &SL->sh_up, &DL->sh_up) ||
            !upload_hg_dev_mat(C, &SL->sh_dn, &DL->sh_dn) ||
            cudaMalloc(&DL->d_exp_base, exp_b) != cudaSuccess) {
            ok = 0;
        } else {
            cudaMemcpy(DL->d_exp_base, SL->exp_base, exp_b, cudaMemcpyHostToDevice);
            release_host_pages(SL->exp_base, exp_b);
        }
    }

    /* Allocate post-t=0 rollback buffers across main-model stateful layers */
    for (int l = 0; ok && l < C->n_layers; l++) {
        dev_hg_layer_t *ML = &C->layers[l];
        if (ML->rec_elems_per_slot > 0u &&
            cudaMalloc(&ML->d_ver_rec_t0, ML->rec_elems_per_slot * sizeof(float)) != cudaSuccess) ok = 0;
        if (ok && ML->conv_elems_per_slot > 0u &&
            cudaMalloc(&ML->d_ver_conv_t0, ML->conv_elems_per_slot * sizeof(float)) != cudaSuccess) ok = 0;
        if (ok && ML->ple_hist_elems_per_slot > 0u &&
            cudaMalloc(&ML->d_ver_ple_t0, ML->ple_hist_elems_per_slot * sizeof(float)) != cudaSuccess) ok = 0;
        if (ok && ML->has_qsa_indexer) {
            size_t tb = (size_t)ML->qsa_compress_ratio * ML->qsa_head_dim * sizeof(float);
            if (cudaMalloc(&ML->d_ver_qsa_tail_t0, tb) != cudaSuccess) ok = 0;
        }
    }

    if (!ok) {
        cudaGetLastError();
        free_hg_mtp_locked(C);
        pthread_mutex_unlock(&g_dev_mu[dev]);
        return 0;
    }

    cudaMemset(C->mtp.d_prev_x_hc, 0, 2u * hc_D * sizeof(float));
    C->mtp.valid_len    = 0;
    C->mtp.pending_cnt  = 0;
    C->mtp.pending_tok0 = 0;
    C->mtp.present      = 1;
    pthread_mutex_unlock(&g_dev_mu[dev]);
    return 1;
}

extern "C" int hg_engine_gpu_step_mtp_verify(
    void *raw_ctx, int cur_tok, int base_pos, int slot_stride,
    float temperature, float top_p, uint64_t seed,
    int *out_tok0, int *out_tok1, int *out_n_accepted
) {
    hg_engine_gpu_ctx_t *C = (hg_engine_gpu_ctx_t *)raw_ctx;
    if (!C || !C->active || C->n_stages > 1 || !C->has_head || !C->mtp.present) return 0;
    if (!out_tok0 || !out_tok1 || !out_n_accepted || base_pos <= 0 || base_pos + 2 > C->max_seq) return 0;

    int dev = C->dev;
    pthread_mutex_lock(&g_dev_mu[dev]);
    if (C->mtp.valid_len < 0) {
        pthread_mutex_unlock(&g_dev_mu[dev]);
        return 0;
    }
    cudaSetDevice(dev);
    cudaStream_t st = g_st[dev];
    uint32_t hc_mult = (C->hc_count > 1u) ? C->hc_count : 1u;
    size_t hc_D = (size_t)hc_mult * C->d_model;

    /* 1. Draft 1 token via 1-layer MTP (`T_mtp = 1` after prefill/reject, `T_mtp = 2` after accept) */
    if (C->mtp.pending_cnt == 1 && C->mtp.valid_len == base_pos - 1) {
        cudaMemcpyAsync(C->mtp.d_hid_in, C->mtp.d_prev_x_hc, hc_D * sizeof(float), cudaMemcpyDeviceToDevice, st);
        launch_mtp_step_locked(C, C->mtp.d_hid_in, &cur_tok, base_pos - 1, 1, slot_stride, 1, st);
    } else if (C->mtp.pending_cnt == 2 && C->mtp.valid_len == base_pos - 2) {
        int m_ids[2] = { C->mtp.pending_tok0, cur_tok };
        cudaMemcpyAsync(C->mtp.d_hid_in, C->mtp.d_prev_x_hc, 2u * hc_D * sizeof(float), cudaMemcpyDeviceToDevice, st);
        launch_mtp_step_locked(C, C->mtp.d_hid_in, m_ids, base_pos - 2, 2, slot_stride, 1, st);
    } else {
        C->mtp.valid_len   = -1;
        C->mtp.pending_cnt = 0;
        pthread_mutex_unlock(&g_dev_mu[dev]);
        return 0;
    }

    if (cudaGetLastError() != cudaSuccess || cudaStreamSynchronize(st) != cudaSuccess) {
        cudaGetLastError();
        C->mtp.valid_len = -1;
        pthread_mutex_unlock(&g_dev_mu[dev]);
        return 0;
    }
    int draft_tok = C->h_argmax_pin[0];
    if (draft_tok < 0 || draft_tok >= (int)C->vocab_size) draft_tok = 0;
    C->mtp.valid_len    = base_pos;
    C->mtp.pending_cnt  = 0;
    C->mtp.pending_tok0 = 0;

    /* 2. Verify `[cur_tok, draft_tok]` in ONE `T = 2` Target CUDA-Graph step! */
    int ver_ids[2]   = { cur_tok, draft_tok };
    int ver_slots[2] = { 0, 0 };
    int ver_pos[2]   = { base_pos, base_pos + 1 };
    int ver_rows[2]  = { 0, 1 };
    int ver_out[2]   = { 0, 0 };

    if (C->h_sample_pin) {
        C->h_sample_pin->temperature = temperature;
        C->h_sample_pin->top_p       = top_p;
        C->h_sample_pin->rng_seed    = seed;
    }
    C->has_pending_sample = 0;
    C->in_mtp_verify      = 1;
    int ok = hg_engine_gpu_step_wave_single_locked(
        C, ver_ids, ver_slots, ver_pos, NULL, 2, slot_stride, ver_rows, 2, ver_out, NULL, NULL
    );
    C->in_mtp_verify = 0;
    if (C->h_sample_pin) {
        C->h_sample_pin->temperature = 0.0f;
        C->h_sample_pin->top_p       = 1.0f;
        C->h_sample_pin->rng_seed    = 0ULL;
    }
    if (!ok) {
        C->mtp.valid_len = -1;
        pthread_mutex_unlock(&g_dev_mu[dev]);
        return 0;
    }

    if (ver_out[0] == draft_tok) {
        /* Draft ACCEPTED: both `ver_out[0]` and `ver_out[1]` are 100% lossless! */
        C->mtp.pending_cnt  = 2;
        C->mtp.pending_tok0 = draft_tok;
        *out_tok0       = ver_out[0];
        *out_tok1       = ver_out[1];
        *out_n_accepted = 2;
    } else {
        /* Draft REJECTED: zero-compute D2D rollback (`~8 us`) to exact post-`t=0` state! */
        restore_target_ver_t0_locked(C, st);
        if (cudaStreamSynchronize(st) != cudaSuccess) {
            cudaGetLastError();
            C->mtp.valid_len = -1;
            pthread_mutex_unlock(&g_dev_mu[dev]);
            return 0;
        }
        C->mtp.pending_cnt  = 1;
        C->mtp.pending_tok0 = 0;
        *out_tok0       = ver_out[0];
        *out_tok1       = -1;
        *out_n_accepted = 1;
    }

    pthread_mutex_unlock(&g_dev_mu[dev]);
    return 1;
}

extern "C" int hg_engine_gpu_rollback_mtp_bonus(void *raw_ctx) {
    hg_engine_gpu_ctx_t *C = (hg_engine_gpu_ctx_t *)raw_ctx;
    if (!C || !C->active || C->n_stages > 1 || !C->mtp.present) return 0;
    int dev = C->dev;
    pthread_mutex_lock(&g_dev_mu[dev]);
    cudaSetDevice(dev);
    cudaStream_t st = g_st[dev];
    restore_target_ver_t0_locked(C, st);
    int ok = (cudaStreamSynchronize(st) == cudaSuccess) ? 1 : 0;
    if (!ok) cudaGetLastError();
    if (C->mtp.pending_cnt == 2) {
        C->mtp.pending_cnt  = 1;
        C->mtp.pending_tok0 = 0;
    }
    pthread_mutex_unlock(&g_dev_mu[dev]);
    return ok;
}

/* ============================================================================================================
 * Generic Multi-GPU Router (`hg_cuda_try_router_topk`) & Slot-Isolated `KDA` Recurrence (`hg_cuda_try_kda_step_slotted`)
 *   Eliminates 2.36 GB/tok CPU router DDR5 scans and 1.0 GB/tok CPU KDA state scans on Multi-GPU MoE models!
 * ============================================================================================================ */

typedef struct {
    const float *h_gate_w;
    int          dev;
    float       *d_gate_w;
    float       *d_gate_b;
} router_cache_t;

static router_cache_t g_router_cache[256];
static int g_n_router_cache = 0;

extern "C" int hg_cuda_try_router_topk(
    const float *h_gate_w, const float *h_gate_b,
    int D, int E_cnt, int top_k, int router_mode, float routed_scale,
    const float *h_x, int T, int *out_sel_idx, float *out_sel_w
) {
    if (!h_gate_w || !h_x || !out_sel_idx || !out_sel_w || T <= 0 || E_cnt <= 0 || E_cnt > 1024 || top_k <= 0 || top_k > 32) {
        return 0;
    }
    pthread_mutex_lock(&g_mu);
    ensure_init_locked();
    if (!g_enabled || g_n_gpus <= 0) { pthread_mutex_unlock(&g_mu); return 0; }

    router_cache_t *rc = NULL;
    for (int i = 0; i < g_n_router_cache; i++) {
        if (g_router_cache[i].h_gate_w == h_gate_w) { rc = &g_router_cache[i]; break; }
    }
    if (!rc) {
        if (g_n_router_cache >= 256) { pthread_mutex_unlock(&g_mu); return 0; }
        size_t gw_b = (size_t)E_cnt * (size_t)D * sizeof(float);
        size_t gb_b = (size_t)E_cnt * sizeof(float);
        int dev_pick = pick_best_fit_gpu_locked(gw_b + gb_b, (size_t)1024 << 20);
        if (dev_pick < 0) { pthread_mutex_unlock(&g_mu); return 0; }
        cudaSetDevice(dev_pick);
        float *dgw = NULL, *dgb = NULL;
        if (cudaMalloc(&dgw, gw_b) != cudaSuccess || (h_gate_b && cudaMalloc(&dgb, gb_b) != cudaSuccess)) {
            if (dgw) cudaFree(dgw);
            if (dgb) cudaFree(dgb);
            cudaGetLastError();
            pthread_mutex_unlock(&g_mu);
            return 0;
        }
        cudaMemcpy(dgw, h_gate_w, gw_b, cudaMemcpyHostToDevice);
        if (h_gate_b) cudaMemcpy(dgb, h_gate_b, gb_b, cudaMemcpyHostToDevice);
        rc = &g_router_cache[g_n_router_cache++];
        rc->h_gate_w = h_gate_w;
        rc->dev      = dev_pick;
        rc->d_gate_w = dgw;
        rc->d_gate_b = dgb;
    }
    router_cache_t rcopy = *rc;
    pthread_mutex_unlock(&g_mu);

    int dev = rcopy.dev;
    pthread_mutex_lock(&g_dev_mu[dev]);
    cudaSetDevice(dev);
    cudaStream_t st = g_st[dev];

    size_t x_b   = (size_t)T * (size_t)D * sizeof(float);
    size_t rl_b  = (size_t)T * (size_t)E_cnt * sizeof(float);
    size_t n_p   = (size_t)T * (size_t)top_k;
    size_t out_b = n_p * (sizeof(int) + sizeof(float));

    if (x_b > g_dxf32_cap[dev]) {
        float *np_ = NULL;
        if (cudaMalloc(&np_, x_b * 2u + 4096u) != cudaSuccess) { cudaGetLastError(); pthread_mutex_unlock(&g_dev_mu[dev]); return 0; }
        if (g_dxf32[dev]) cudaFree(g_dxf32[dev]);
        g_dxf32[dev] = np_; g_dxf32_cap[dev] = x_b * 2u + 4096u;
    }
    if (rl_b > g_dy_cap[dev]) {
        float *np_ = NULL;
        if (cudaMalloc(&np_, rl_b * 2u + 4096u) != cudaSuccess) { cudaGetLastError(); pthread_mutex_unlock(&g_dev_mu[dev]); return 0; }
        if (g_dy[dev]) cudaFree(g_dy[dev]);
        g_dy[dev] = np_; g_dy_cap[dev] = rl_b * 2u + 4096u;
    }
    if (n_p > g_dpair_cap[dev]) {
        size_t nc = n_p * 2u + 64u;
        int *nt = NULL, *ns = NULL; float *nw = NULL;
        if (cudaMalloc(&nt, nc * sizeof(int)) != cudaSuccess ||
            cudaMalloc(&ns, nc * sizeof(int)) != cudaSuccess ||
            cudaMalloc(&nw, nc * sizeof(float)) != cudaSuccess) {
            if (nt) cudaFree(nt); if (ns) cudaFree(ns); if (nw) cudaFree(nw);
            cudaGetLastError(); pthread_mutex_unlock(&g_dev_mu[dev]); return 0;
        }
        if (g_dptok[dev]) cudaFree(g_dptok[dev]);
        if (g_dpslot[dev]) cudaFree(g_dpslot[dev]);
        if (g_dpw[dev]) cudaFree(g_dpw[dev]);
        g_dptok[dev] = nt; g_dpslot[dev] = ns; g_dpw[dev] = nw; g_dpair_cap[dev] = nc;
    }
    if (!ensure_pinned_bufs_locked(dev, x_b, out_b + 64u)) {
        pthread_mutex_unlock(&g_dev_mu[dev]);
        return 0;
    }

    memcpy(g_pin_in[dev], h_x, x_b);
    cudaMemcpyAsync(g_dxf32[dev], g_pin_in[dev], x_b, cudaMemcpyHostToDevice, st);
    int r_blocks = (E_cnt + 7) / 8;
    k_hg_moe_router_dots<<<dim3((unsigned int)r_blocks, (unsigned int)T), 256, 0, st>>>(
        g_dxf32[dev], rcopy.d_gate_w, D, E_cnt, T, g_dy[dev]
    );
    k_hg_moe_router_topk<<<T, 256, 0, st>>>(
        g_dy[dev], rcopy.d_gate_b, E_cnt, top_k, router_mode, routed_scale,
        g_dptok[dev], g_dpslot[dev], g_dpw[dev]
    );
    cudaMemcpyAsync(g_pin_out[dev], g_dpslot[dev], n_p * sizeof(int), cudaMemcpyDeviceToHost, st);
    cudaMemcpyAsync(g_pin_out[dev] + n_p * sizeof(int), g_dpw[dev], n_p * sizeof(float), cudaMemcpyDeviceToHost, st);
    if (cudaStreamSynchronize(st) != cudaSuccess) {
        cudaGetLastError();
        pthread_mutex_unlock(&g_dev_mu[dev]);
        return 0;
    }
    memcpy(out_sel_idx, g_pin_out[dev], n_p * sizeof(int));
    memcpy(out_sel_w, g_pin_out[dev] + n_p * sizeof(int), n_p * sizeof(float));
    pthread_mutex_unlock(&g_dev_mu[dev]);
    return 1;
}

/* Register-Resident `[H x 128 x 128]` KDA Per-Channel Decay Recurrence Kernel */
__global__ void k_hg_kda_recurrence_slotted(
    const float * __restrict__ q_c, const float * __restrict__ k_c, const float * __restrict__ v_c,
    const float * __restrict__ b_raw, const float * __restrict__ fb_o, const float * __restrict__ g_raw,
    const float * __restrict__ dtb, const float * __restrict__ A_neg, const float * __restrict__ o_norm,
    float * __restrict__ S_state, int H_heads,
    const hg_slot_run_t * __restrict__ runs, int n_runs,
    float * __restrict__ a_out
) {
    int h = blockIdx.x, ri = blockIdx.y, tid = threadIdx.x; /* 256 threads: vd = tid>>1, hk = tid&1 */
    if (h >= H_heads || ri >= n_runs) return;

    hg_slot_run_t run = runs[ri];
    int C_dim = H_heads * 128;
    int vd = tid >> 1;
    int hk = tid & 1;
    int kd_base = hk * 64;
    float b_a = -A_neg[h];

    float *st_base = S_state + ((size_t)run.slot * (size_t)H_heads + (size_t)h) * 16384u + (size_t)vd * 128u + kd_base;
    float s_reg[64];
    if (run.first_pos == 0) {
        #pragma unroll
        for (int j = 0; j < 64; j++) s_reg[j] = 0.0f;
    } else {
        #pragma unroll
        for (int j = 0; j < 64; j += 4) {
            float4 ld = *reinterpret_cast<const float4 *>(&st_base[j]);
            s_reg[j + 0] = ld.x; s_reg[j + 1] = ld.y; s_reg[j + 2] = ld.z; s_reg[j + 3] = ld.w;
        }
    }

    __shared__ float sqn[128], skn[128], sv_sh[128], sdec[128], sy[128];
    __shared__ float s_nrm[2][4];

    for (int step = 0; step < run.len; step++) {
        int t = run.start_t + step;
        size_t off_t = (size_t)t * (size_t)C_dim + (size_t)h * 128u;
        if (tid < 128) {
            float qv = q_c[off_t + tid];
            float kv = k_c[off_t + tid];
            sv_sh[tid] = v_c[off_t + tid];
            float g_arg = b_a * (fb_o[off_t + tid] + dtb[h * 128 + tid]);
            sdec[tid] = expf(-5.0f / (1.0f + expf(-g_arg)));
            sqn[tid] = qv; skn[tid] = kv;

            float sq = qv * qv, sk = kv * kv;
            int lane = tid & 31, wid = tid >> 5;
            #pragma unroll
            for (int m = 16; m > 0; m >>= 1) { sq += d_shfl_xor_f32(sq, m); sk += d_shfl_xor_f32(sk, m); }
            if (lane == 0) { s_nrm[0][wid] = sq; s_nrm[1][wid] = sk; }
        }
        __syncthreads();
        if (tid < 128) {
            float sq_tot = s_nrm[0][0] + s_nrm[0][1] + s_nrm[0][2] + s_nrm[0][3];
            float sk_tot = s_nrm[1][0] + s_nrm[1][1] + s_nrm[1][2] + s_nrm[1][3];
            sqn[tid] *= rsqrtf(sq_tot + 1e-6f) * 0.08838834764831845f;
            skn[tid] *= rsqrtf(sk_tot + 1e-6f);
        }
        __syncthreads();

        float beta = 1.0f / (1.0f + expf(-b_raw[(size_t)t * (size_t)H_heads + h]));
        float pred_h = 0.0f;
        #pragma unroll
        for (int j = 0; j < 64; j++) {
            float sv = s_reg[j] * sdec[kd_base + j];
            s_reg[j] = sv;
            pred_h += sv * skn[kd_base + j];
        }
        float pred = pred_h + d_shfl_xor_f32(pred_h, 1);
        float vd_val = beta * (sv_sh[vd] - pred);

        float yv_h = 0.0f;
        #pragma unroll
        for (int j = 0; j < 64; j++) {
            float sv = s_reg[j] + vd_val * skn[kd_base + j];
            s_reg[j] = sv;
            yv_h += sv * sqn[kd_base + j];
        }
        float yv = yv_h + d_shfl_xor_f32(yv_h, 1);
        if (hk == 0) sy[vd] = yv;
        __syncthreads();

        if (tid < 128 && a_out != NULL) {
            float ss = sy[tid] * sy[tid];
            int lane = tid & 31, wid = tid >> 5;
            #pragma unroll
            for (int m = 16; m > 0; m >>= 1) ss += d_shfl_xor_f32(ss, m);
            if (lane == 0) s_nrm[0][wid] = ss;
        }
        __syncthreads();
        if (tid < 128 && a_out != NULL) {
            float ss_tot = s_nrm[0][0] + s_nrm[0][1] + s_nrm[0][2] + s_nrm[0][3];
            float inv = rsqrtf(ss_tot * (1.0f / 128.0f) + 1e-5f);
            float gv = 1.0f / (1.0f + expf(-g_raw[off_t + tid]));
            a_out[off_t + tid] = (sy[tid] * inv * o_norm[tid]) * gv;
        }
        __syncthreads();
    }

    #pragma unroll
    for (int j = 0; j < 64; j += 4) {
        *reinterpret_cast<float4 *>(&st_base[j]) = make_float4(s_reg[j + 0], s_reg[j + 1], s_reg[j + 2], s_reg[j + 3]);
    }
}

typedef struct {
    const void *key;
    int         dev, max_slots, H_heads, hd, rb_T;
    float      *d_qc, *d_kc, *d_vc, *d_dtb, *d_A_neg, *d_o_norm;
    float      *d_S, *d_cq, *d_ck, *d_cv;
    float      *d_S_bak, *d_cq_bak, *d_ck_bak, *d_cv_bak;
    float      *d_rb_buf; /* saved [8 tokens] raw q,k,v,b,fb,g for speculative rollback */
    float      *d_work;   /* per-layer scratch for q_raw..a_out */
    size_t      work_tok_cap;
    int        *d_meta;
} kda_gpu_layer_t;

static kda_gpu_layer_t g_kda_layers[128];
static int g_n_kda_layers = 0;

extern "C" void hg_cuda_kda_reset_slot(int slot) {
    pthread_mutex_lock(&g_mu);
    int n = g_n_kda_layers;
    pthread_mutex_unlock(&g_mu);
    for (int i = 0; i < n; i++) {
        kda_gpu_layer_t *L = &g_kda_layers[i];
        if (slot >= L->max_slots) continue;
        int dev = L->dev;
        pthread_mutex_lock(&g_dev_mu[dev]);
        cudaSetDevice(dev);
        cudaStream_t st = g_st[dev];
        size_t s_one = (size_t)L->H_heads * 16384u * sizeof(float);
        size_t c_one = 3u * (size_t)(L->H_heads * L->hd) * sizeof(float);
        if (slot < 0) {
            cudaMemsetAsync(L->d_S,  0, (size_t)L->max_slots * s_one, st);
            cudaMemsetAsync(L->d_cq, 0, (size_t)L->max_slots * c_one, st);
            cudaMemsetAsync(L->d_ck, 0, (size_t)L->max_slots * c_one, st);
            cudaMemsetAsync(L->d_cv, 0, (size_t)L->max_slots * c_one, st);
        } else {
            size_t so = (size_t)slot * (size_t)L->H_heads * 16384u;
            size_t co = (size_t)slot * 3u * (size_t)(L->H_heads * L->hd);
            cudaMemsetAsync(L->d_S  + so, 0, s_one, st);
            cudaMemsetAsync(L->d_cq + co, 0, c_one, st);
            cudaMemsetAsync(L->d_ck + co, 0, c_one, st);
            cudaMemsetAsync(L->d_cv + co, 0, c_one, st);
        }
        pthread_mutex_unlock(&g_dev_mu[dev]);
    }
    for (int g = 0; g < g_n_gpus; g++) {
        int dev = g_gpus[g];
        pthread_mutex_lock(&g_dev_mu[dev]);
        cudaSetDevice(dev);
        cudaStreamSynchronize(g_st[dev]);
        pthread_mutex_unlock(&g_dev_mu[dev]);
    }
}

extern "C" void hg_cuda_kda_reset_all(void) {
    hg_cuda_kda_reset_slot(-1);
}

extern "C" int hg_cuda_try_kda_step_slotted(
    const void *layer_key, int max_slots, int H_heads, int hd,
    const float *h_qc, const float *h_kc, const float *h_vc,
    const float *h_dtb, const float *h_A_neg, const float *h_o_norm,
    const float *h_q_raw, const float *h_k_raw, const float *h_v_raw,
    const float *h_b_raw, const float *h_fb_o, const float *h_g_raw,
    const int *h_slots, const int *h_pos, int save_rollback, int T,
    float *out_a_out
) {
    if (!layer_key || hd != 128 || T <= 0 || max_slots <= 0) return 0;
    int C_dim = H_heads * hd;

    pthread_mutex_lock(&g_mu);
    ensure_init_locked();
    if (!g_enabled || g_n_gpus <= 0) { pthread_mutex_unlock(&g_mu); return 0; }

    kda_gpu_layer_t *L = NULL;
    for (int i = 0; i < g_n_kda_layers; i++) {
        if (g_kda_layers[i].key == layer_key) { L = &g_kda_layers[i]; break; }
    }
    if (!L) {
        if (g_n_kda_layers >= 128) { pthread_mutex_unlock(&g_mu); return 0; }
        size_t s_slot_b = (size_t)H_heads * 16384u * sizeof(float);
        size_t c_slot_b = 3u * (size_t)C_dim * sizeof(float);
        size_t tot_need = (size_t)max_slots * (s_slot_b + 3u * c_slot_b) + s_slot_b + 3u * c_slot_b + (64u << 20);
        int dev_pick = pick_best_fit_gpu_locked(tot_need, (size_t)1024 << 20);
        if (dev_pick < 0) { pthread_mutex_unlock(&g_mu); return 0; }
        cudaSetDevice(dev_pick);

        kda_gpu_layer_t nl;
        memset(&nl, 0, sizeof(nl));
        nl.key = layer_key; nl.dev = dev_pick; nl.max_slots = max_slots; nl.H_heads = H_heads; nl.hd = hd;
        size_t rb_floats = 8u * (size_t)(5 * C_dim + H_heads);
        if (!upload_f32_1d(h_qc, (size_t)C_dim * 4u, &nl.d_qc) ||
            !upload_f32_1d(h_kc, (size_t)C_dim * 4u, &nl.d_kc) ||
            !upload_f32_1d(h_vc, (size_t)C_dim * 4u, &nl.d_vc) ||
            !upload_f32_1d(h_dtb, (size_t)C_dim, &nl.d_dtb) ||
            !upload_f32_1d(h_A_neg, (size_t)H_heads, &nl.d_A_neg) ||
            !upload_f32_1d(h_o_norm, (size_t)hd, &nl.d_o_norm) ||
            cudaMalloc(&nl.d_S,      (size_t)max_slots * s_slot_b) != cudaSuccess ||
            cudaMalloc(&nl.d_cq,     (size_t)max_slots * c_slot_b) != cudaSuccess ||
            cudaMalloc(&nl.d_ck,     (size_t)max_slots * c_slot_b) != cudaSuccess ||
            cudaMalloc(&nl.d_cv,     (size_t)max_slots * c_slot_b) != cudaSuccess ||
            cudaMalloc(&nl.d_S_bak,  s_slot_b) != cudaSuccess ||
            cudaMalloc(&nl.d_cq_bak, c_slot_b) != cudaSuccess ||
            cudaMalloc(&nl.d_ck_bak, c_slot_b) != cudaSuccess ||
            cudaMalloc(&nl.d_cv_bak, c_slot_b) != cudaSuccess ||
            cudaMalloc(&nl.d_rb_buf, rb_floats * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&nl.d_meta,   8192u * sizeof(int)) != cudaSuccess) {
            cudaGetLastError();
            if (nl.d_qc) cudaFree(nl.d_qc); if (nl.d_kc) cudaFree(nl.d_kc); if (nl.d_vc) cudaFree(nl.d_vc);
            if (nl.d_dtb) cudaFree(nl.d_dtb); if (nl.d_A_neg) cudaFree(nl.d_A_neg); if (nl.d_o_norm) cudaFree(nl.d_o_norm);
            if (nl.d_S) cudaFree(nl.d_S); if (nl.d_cq) cudaFree(nl.d_cq); if (nl.d_ck) cudaFree(nl.d_ck); if (nl.d_cv) cudaFree(nl.d_cv);
            if (nl.d_S_bak) cudaFree(nl.d_S_bak); if (nl.d_cq_bak) cudaFree(nl.d_cq_bak);
            if (nl.d_ck_bak) cudaFree(nl.d_ck_bak); if (nl.d_cv_bak) cudaFree(nl.d_cv_bak);
            if (nl.d_rb_buf) cudaFree(nl.d_rb_buf); if (nl.d_meta) cudaFree(nl.d_meta);
            pthread_mutex_unlock(&g_mu);
            return 0;
        }
        cudaMemset(nl.d_S,  0, (size_t)max_slots * s_slot_b);
        cudaMemset(nl.d_cq, 0, (size_t)max_slots * c_slot_b);
        cudaMemset(nl.d_ck, 0, (size_t)max_slots * c_slot_b);
        cudaMemset(nl.d_cv, 0, (size_t)max_slots * c_slot_b);
        g_kda_layers[g_n_kda_layers] = nl;
        L = &g_kda_layers[g_n_kda_layers++];
    }
    pthread_mutex_unlock(&g_mu);

    if (T > 1024) return 0;
    int dev = L->dev;
    pthread_mutex_lock(&g_dev_mu[dev]);
    cudaSetDevice(dev);
    cudaStream_t st = g_st[dev];

    /* Ensure per-layer work buffer holds `[q_raw, k_raw, v_raw, q_c, k_c, v_c, fb_o, g_raw, a_out, b_raw]` */
    if ((size_t)T > L->work_tok_cap) {
        size_t nc = (size_t)T < 64u ? 64u : (size_t)T * 2u;
        size_t wf = nc * (size_t)(9 * C_dim + H_heads);
        float *nw = NULL;
        if (cudaMalloc(&nw, wf * sizeof(float)) != cudaSuccess) {
            cudaGetLastError(); pthread_mutex_unlock(&g_dev_mu[dev]); return 0;
        }
        if (L->d_work) cudaFree(L->d_work);
        L->d_work = nw; L->work_tok_cap = nc;
    }

    size_t vec_f = (size_t)T * (size_t)C_dim;
    size_t b_f   = (size_t)T * (size_t)H_heads;
    float *d_qr  = L->d_work;
    float *d_kr  = d_qr  + vec_f;
    float *d_vr  = d_kr  + vec_f;
    float *d_fb  = d_vr  + vec_f;
    float *d_gr  = d_fb  + vec_f;
    float *d_br  = d_gr  + vec_f;
    float *d_qc_o = d_br + b_f;
    float *d_kc_o = d_qc_o + vec_f;
    float *d_vc_o = d_kc_o + vec_f;
    float *d_ao   = d_vc_o + vec_f;

    size_t in_floats = 5u * vec_f + b_f;
    size_t in_b      = in_floats * sizeof(float) + (size_t)(6 * T) * sizeof(int) + 64u;
    size_t out_b     = vec_f * sizeof(float);
    if (!ensure_pinned_bufs_locked(dev, in_b, out_b)) {
        pthread_mutex_unlock(&g_dev_mu[dev]);
        return 0;
    }

    float *pin_f = reinterpret_cast<float *>(g_pin_in[dev]);
    memcpy(pin_f + 0 * vec_f, h_q_raw, vec_f * sizeof(float));
    memcpy(pin_f + 1 * vec_f, h_k_raw, vec_f * sizeof(float));
    memcpy(pin_f + 2 * vec_f, h_v_raw, vec_f * sizeof(float));
    memcpy(pin_f + 3 * vec_f, h_fb_o,  vec_f * sizeof(float));
    memcpy(pin_f + 4 * vec_f, h_g_raw, vec_f * sizeof(float));
    memcpy(pin_f + 5 * vec_f, h_b_raw, b_f   * sizeof(float));

    int *pin_i = reinterpret_cast<int *>(pin_f + in_floats);
    memcpy(pin_i,     h_slots, (size_t)T * sizeof(int));
    memcpy(pin_i + T, h_pos,   (size_t)T * sizeof(int));
    hg_slot_run_t *h_runs = reinterpret_cast<hg_slot_run_t *>(pin_i + 2 * T);
    int n_runs = 0, tc = 0;
    while (tc < T) {
        int s = h_slots[tc], p0 = h_pos[tc], ln = 1;
        while (tc + ln < T && h_slots[tc + ln] == s && h_pos[tc + ln] == p0 + ln) ln++;
        h_runs[n_runs].slot = s; h_runs[n_runs].start_t = tc; h_runs[n_runs].len = ln; h_runs[n_runs].first_pos = p0;
        n_runs++; tc += ln;
    }

    cudaMemcpyAsync(d_qr, L->d_work == d_qr ? pin_f : pin_f, in_floats * sizeof(float), cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(L->d_meta, pin_i, (size_t)(2 * T + 4 * n_runs) * sizeof(int), cudaMemcpyHostToDevice, st);

    if (save_rollback && T <= 8 && h_slots[0] == 0) {
        size_t s_slot_b = (size_t)H_heads * 16384u * sizeof(float);
        size_t c_slot_b = 3u * (size_t)C_dim * sizeof(float);
        L->rb_T = T;
        cudaMemcpyAsync(L->d_S_bak,  L->d_S,  s_slot_b, cudaMemcpyDeviceToDevice, st);
        cudaMemcpyAsync(L->d_cq_bak, L->d_cq, c_slot_b, cudaMemcpyDeviceToDevice, st);
        cudaMemcpyAsync(L->d_ck_bak, L->d_ck, c_slot_b, cudaMemcpyDeviceToDevice, st);
        cudaMemcpyAsync(L->d_cv_bak, L->d_cv, c_slot_b, cudaMemcpyDeviceToDevice, st);
        cudaMemcpyAsync(L->d_rb_buf, d_qr, in_floats * sizeof(float), cudaMemcpyDeviceToDevice, st);
    }

    int *d_slots = L->d_meta;
    int *d_pos   = L->d_meta + T;
    hg_slot_run_t *d_runs = reinterpret_cast<hg_slot_run_t *>(L->d_meta + 2 * T);
    int c_blocks = (C_dim + 255) / 256;

    k_hg_conv1d_4tap_slotted<<<dim3((unsigned int)c_blocks, (unsigned int)T), 256, 0, st>>>(
        d_qr, C_dim, 0, C_dim, L->d_qc, NULL, L->d_cq, d_slots, d_pos, T, 0, d_qc_o
    );
    k_hg_conv1d_4tap_slotted<<<dim3((unsigned int)c_blocks, (unsigned int)T), 256, 0, st>>>(
        d_kr, C_dim, 0, C_dim, L->d_kc, NULL, L->d_ck, d_slots, d_pos, T, 0, d_kc_o
    );
    k_hg_conv1d_4tap_slotted<<<dim3((unsigned int)c_blocks, (unsigned int)T), 256, 0, st>>>(
        d_vr, C_dim, 0, C_dim, L->d_vc, NULL, L->d_cv, d_slots, d_pos, T, 0, d_vc_o
    );
    k_hg_update_conv_hist<<<dim3((unsigned int)c_blocks, (unsigned int)n_runs), 256, 0, st>>>(d_qr, C_dim, 0, C_dim, L->d_cq, d_runs, n_runs);
    k_hg_update_conv_hist<<<dim3((unsigned int)c_blocks, (unsigned int)n_runs), 256, 0, st>>>(d_kr, C_dim, 0, C_dim, L->d_ck, d_runs, n_runs);
    k_hg_update_conv_hist<<<dim3((unsigned int)c_blocks, (unsigned int)n_runs), 256, 0, st>>>(d_vr, C_dim, 0, C_dim, L->d_cv, d_runs, n_runs);

    k_hg_kda_recurrence_slotted<<<dim3((unsigned int)H_heads, (unsigned int)n_runs), 256, 0, st>>>(
        d_qc_o, d_kc_o, d_vc_o, d_br, d_fb, d_gr, L->d_dtb, L->d_A_neg, L->d_o_norm,
        L->d_S, H_heads, d_runs, n_runs, d_ao
    );
    cudaMemcpyAsync(g_pin_out[dev], d_ao, out_b, cudaMemcpyDeviceToHost, st);
    if (cudaStreamSynchronize(st) != cudaSuccess) {
        cudaGetLastError();
        pthread_mutex_unlock(&g_dev_mu[dev]);
        return 0;
    }
    memcpy(out_a_out, g_pin_out[dev], out_b);
    pthread_mutex_unlock(&g_dev_mu[dev]);
    return 1;
}

extern "C" int hg_cuda_kda_rollback(const void *layer_key, int base_pos, int keep_n) {
    pthread_mutex_lock(&g_mu);
    kda_gpu_layer_t *L = NULL;
    for (int i = 0; i < g_n_kda_layers; i++) {
        if (g_kda_layers[i].key == layer_key) { L = &g_kda_layers[i]; break; }
    }
    pthread_mutex_unlock(&g_mu);
    if (!L) return 0;

    int dev = L->dev;
    int H_heads = L->H_heads, C_dim = H_heads * L->hd;
    pthread_mutex_lock(&g_dev_mu[dev]);
    cudaSetDevice(dev);
    cudaStream_t st = g_st[dev];

    size_t s_slot_b = (size_t)H_heads * 16384u * sizeof(float);
    size_t c_slot_b = 3u * (size_t)C_dim * sizeof(float);
    cudaMemcpyAsync(L->d_S,  L->d_S_bak,  s_slot_b, cudaMemcpyDeviceToDevice, st);
    cudaMemcpyAsync(L->d_cq, L->d_cq_bak, c_slot_b, cudaMemcpyDeviceToDevice, st);
    cudaMemcpyAsync(L->d_ck, L->d_ck_bak, c_slot_b, cudaMemcpyDeviceToDevice, st);
    cudaMemcpyAsync(L->d_cv, L->d_cv_bak, c_slot_b, cudaMemcpyDeviceToDevice, st);

    if (keep_n > 0 && keep_n <= L->rb_T && L->rb_T <= 8 && L->d_work) {
        int rT = L->rb_T;
        size_t vec_f = (size_t)rT * (size_t)C_dim;
        float *d_qr   = L->d_rb_buf;
        float *d_kr   = d_qr + vec_f;
        float *d_vr   = d_kr + vec_f;
        float *d_fb   = d_vr + vec_f;
        float *d_gr   = d_fb + vec_f;
        float *d_br   = d_gr + vec_f;
        float *d_qc_o = L->d_work;
        float *d_kc_o = d_qc_o + (size_t)keep_n * (size_t)C_dim;
        float *d_vc_o = d_kc_o + (size_t)keep_n * (size_t)C_dim;

        int h_meta[20];
        for (int t = 0; t < keep_n; t++) {
            h_meta[t]          = 0;
            h_meta[keep_n + t] = base_pos + t;
        }
        hg_slot_run_t *hr = reinterpret_cast<hg_slot_run_t *>(h_meta + 2 * keep_n);
        hr->slot = 0; hr->start_t = 0; hr->len = keep_n; hr->first_pos = base_pos;
        cudaMemcpyAsync(L->d_meta, h_meta, (size_t)(2 * keep_n + 4) * sizeof(int), cudaMemcpyHostToDevice, st);

        int *d_slots = L->d_meta;
        int *d_pos   = L->d_meta + keep_n;
        hg_slot_run_t *d_runs = reinterpret_cast<hg_slot_run_t *>(L->d_meta + 2 * keep_n);
        int c_blocks = (C_dim + 255) / 256;

        k_hg_conv1d_4tap_slotted<<<dim3((unsigned int)c_blocks, (unsigned int)keep_n), 256, 0, st>>>(
            d_qr, C_dim, 0, C_dim, L->d_qc, NULL, L->d_cq, d_slots, d_pos, keep_n, 0, d_qc_o
        );
        k_hg_conv1d_4tap_slotted<<<dim3((unsigned int)c_blocks, (unsigned int)keep_n), 256, 0, st>>>(
            d_kr, C_dim, 0, C_dim, L->d_kc, NULL, L->d_ck, d_slots, d_pos, keep_n, 0, d_kc_o
        );
        k_hg_conv1d_4tap_slotted<<<dim3((unsigned int)c_blocks, (unsigned int)keep_n), 256, 0, st>>>(
            d_vr, C_dim, 0, C_dim, L->d_vc, NULL, L->d_cv, d_slots, d_pos, keep_n, 0, d_vc_o
        );
        k_hg_update_conv_hist<<<dim3((unsigned int)c_blocks, 1u), 256, 0, st>>>(d_qr, C_dim, 0, C_dim, L->d_cq, d_runs, 1);
        k_hg_update_conv_hist<<<dim3((unsigned int)c_blocks, 1u), 256, 0, st>>>(d_kr, C_dim, 0, C_dim, L->d_ck, d_runs, 1);
        k_hg_update_conv_hist<<<dim3((unsigned int)c_blocks, 1u), 256, 0, st>>>(d_vr, C_dim, 0, C_dim, L->d_cv, d_runs, 1);

        k_hg_kda_recurrence_slotted<<<dim3((unsigned int)H_heads, 1u), 256, 0, st>>>(
            d_qc_o, d_kc_o, d_vc_o, d_br, d_fb, d_gr, L->d_dtb, L->d_A_neg, L->d_o_norm,
            L->d_S, H_heads, d_runs, 1, NULL
        );
    }
    cudaStreamSynchronize(st);
    pthread_mutex_unlock(&g_dev_mu[dev]);
    return 1;
}

/* ============================================================================================================
 * Phase 0 Native `HG` Media & Large-T Accelerator Primitives (`libhg_cuda_accel.so` -> `libhg_media_engine.so`)
 *   1. `k_hg_flash_attn_tc_bf16`: Non-causal & causal Tensor-Core FlashAttention-2 (`m16n8k16.f32.bf16.bf16.f32`)
 *      supporting arbitrary `(B, Tq, Tk, Hq, Hkv, hd in {64, 128})` for FLUX.2, Wan 2.2, ACE-Step, Parakeet & ViT.
 *   2. `hg_cuda_media_*`: Device-resident HG4/HG8 Tensor-Core GEMM (`k_dev_hg_16r_imma64`), fused AdaLN-Zero
 *      modulation, GroupNorm(32)+SiLU, and 1D/2D/3D/4D axial RoPE.
 * ============================================================================================================ */

__device__ __forceinline__ uint32_t d_pack_bf16x2(float f0, float f1) {
    uint16_t b0 = d_f32_to_bf16_rne(f0);
    uint16_t b1 = d_f32_to_bf16_rne(f1);
    return (uint32_t)b0 | ((uint32_t)b1 << 16);
}

#if !defined(__HIP_PLATFORM_AMD__)
template <int HD>
__global__ __launch_bounds__(128, 2) void k_hg_flash_attn_tc_bf16(
    const float * __restrict__ Q, /* [B, Tq, Hq, HD] */
    const float * __restrict__ K, /* [B, Tk, Hkv, HD] */
    const float * __restrict__ V, /* [B, Tk, Hkv, HD] */
    float * __restrict__ O,       /* [B, Tq, Hq, HD] */
    int B, int Tq, int Tk, int Hq, int Hkv, float scale, int is_causal
) {
#if __CUDA_ARCH__ >= 800
    constexpr int d_u32   = HD >> 1;  /* 32 or 64 */
    constexpr int d_f4    = HD >> 2;  /* 16 or 32 */
    constexpr int d_steps = HD >> 4;  /* 4 or 8 */
    constexpr int d_tiles = HD >> 3;  /* 8 or 16 */

    int qb = blockIdx.x * 64;
    int hq = blockIdx.y;
    int bi = blockIdx.z;
    if (qb >= Tq || hq >= Hq || bi >= B) return;

    int hkv  = hq / (Hq / Hkv);
    int tid  = threadIdx.x; /* 0..127 */
    int wid  = tid >> 5;    /* 0..3 */
    int lane = tid & 31;
    int gid  = lane >> 2;   /* 0..7 */
    int tid4 = lane & 3;    /* 0..3 */

    __shared__ uint32_t sm_Q[64][d_u32 + 2];
    __shared__ uint32_t sm_KT[32][d_u32 + 2];
    __shared__ uint32_t sm_VT[HD][18];
    __shared__ uint32_t sm_P[64][18];

    /* Cooperatively load Q tile `[64, HD]` via coalesced `float4` loads */
    #pragma unroll
    for (int idx = tid; idx < 64 * d_f4; idx += 128) {
        int qr = idx / d_f4;
        int c4 = idx % d_f4;
        int gq = qb + qr;
        if (gq < Tq) {
            float4 qv = __ldg(reinterpret_cast<const float4 *>(Q + (((size_t)bi * Tq + gq) * Hq + hq) * HD + c4 * 4));
            sm_Q[qr][2 * c4 + 0] = d_pack_bf16x2(qv.x, qv.y);
            sm_Q[qr][2 * c4 + 1] = d_pack_bf16x2(qv.z, qv.w);
        } else {
            sm_Q[qr][2 * c4 + 0] = 0u;
            sm_Q[qr][2 * c4 + 1] = 0u;
        }
    }
    __syncthreads();

    float m0 = -1e30f, m1 = -1e30f;
    float l0 = 0.0f,   l1 = 0.0f;
    float o_acc[d_tiles][4];
    #pragma unroll
    for (int dt = 0; dt < d_tiles; dt++) {
        o_acc[dt][0] = 0.0f; o_acc[dt][1] = 0.0f;
        o_acc[dt][2] = 0.0f; o_acc[dt][3] = 0.0f;
    }

    int q_row0 = qb + wid * 16 + gid;
    int q_row1 = q_row0 + 8;
    int kv_end = is_causal ? ((qb + 64 < Tk) ? (qb + 64) : Tk) : Tk;

    for (int kb = 0; kb < kv_end; kb += 32) {
        #pragma unroll
        for (int idx = tid; idx < 32 * d_f4; idx += 128) {
            int kr = idx / d_f4;
            int c4 = idx % d_f4;
            int gk = kb + kr;
            if (gk < Tk) {
                float4 kv = __ldg(reinterpret_cast<const float4 *>(K + (((size_t)bi * Tk + gk) * Hkv + hkv) * HD + c4 * 4));
                sm_KT[kr][2 * c4 + 0] = d_pack_bf16x2(kv.x, kv.y);
                sm_KT[kr][2 * c4 + 1] = d_pack_bf16x2(kv.z, kv.w);
            } else {
                sm_KT[kr][2 * c4 + 0] = 0u;
                sm_KT[kr][2 * c4 + 1] = 0u;
            }
        }
        __syncthreads();

        float s_acc[4][4];
        #pragma unroll
        for (int nt = 0; nt < 4; nt++) {
            s_acc[nt][0] = 0.0f; s_acc[nt][1] = 0.0f;
            s_acc[nt][2] = 0.0f; s_acc[nt][3] = 0.0f;
        }
        int wr0 = wid * 16 + gid;
        int wr1 = wr0 + 8;
        #pragma unroll
        for (int ks = 0; ks < d_steps; ks++) {
            int kc = ks * 8;
            uint32_t a0 = sm_Q[wr0][kc + tid4];
            uint32_t a1 = sm_Q[wr1][kc + tid4];
            uint32_t a2 = sm_Q[wr0][kc + 4 + tid4];
            uint32_t a3 = sm_Q[wr1][kc + 4 + tid4];
            #pragma unroll
            for (int nt = 0; nt < 4; nt++) {
                int kr = nt * 8 + gid;
                uint32_t b0 = sm_KT[kr][kc + tid4];
                uint32_t b1 = sm_KT[kr][kc + 4 + tid4];
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(s_acc[nt][0]), "=f"(s_acc[nt][1]), "=f"(s_acc[nt][2]), "=f"(s_acc[nt][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
                      "r"(b0), "r"(b1),
                      "f"(s_acc[nt][0]), "f"(s_acc[nt][1]), "f"(s_acc[nt][2]), "f"(s_acc[nt][3])
                );
            }
        }

        float mx0 = m0, mx1 = m1;
        #pragma unroll
        for (int nt = 0; nt < 4; nt++) {
            int gk0 = kb + nt * 8 + 2 * tid4 + 0;
            int gk1 = gk0 + 1;
            s_acc[nt][0] = (gk0 < Tk && (!is_causal || gk0 <= q_row0)) ? (s_acc[nt][0] * scale) : -1e30f;
            s_acc[nt][1] = (gk1 < Tk && (!is_causal || gk1 <= q_row0)) ? (s_acc[nt][1] * scale) : -1e30f;
            s_acc[nt][2] = (gk0 < Tk && (!is_causal || gk0 <= q_row1)) ? (s_acc[nt][2] * scale) : -1e30f;
            s_acc[nt][3] = (gk1 < Tk && (!is_causal || gk1 <= q_row1)) ? (s_acc[nt][3] * scale) : -1e30f;
            mx0 = fmaxf(mx0, fmaxf(s_acc[nt][0], s_acc[nt][1]));
            mx1 = fmaxf(mx1, fmaxf(s_acc[nt][2], s_acc[nt][3]));
        }
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));

        float alpha0 = expf(m0 - mx0);
        float alpha1 = expf(m1 - mx1);
        #pragma unroll
        for (int dt = 0; dt < d_tiles; dt++) {
            o_acc[dt][0] *= alpha0; o_acc[dt][1] *= alpha0;
            o_acc[dt][2] *= alpha1; o_acc[dt][3] *= alpha1;
        }

        float sum0 = 0.0f, sum1 = 0.0f;
        #pragma unroll
        for (int nt = 0; nt < 4; nt++) {
            float p00 = (mx0 > -1e29f) ? expf(s_acc[nt][0] - mx0) : 0.0f;
            float p01 = (mx0 > -1e29f) ? expf(s_acc[nt][1] - mx0) : 0.0f;
            float p10 = (mx1 > -1e29f) ? expf(s_acc[nt][2] - mx1) : 0.0f;
            float p11 = (mx1 > -1e29f) ? expf(s_acc[nt][3] - mx1) : 0.0f;
            sum0 += p00 + p01;
            sum1 += p10 + p11;
            sm_P[wr0][nt * 4 + tid4] = d_pack_bf16x2(p00, p01);
            sm_P[wr1][nt * 4 + tid4] = d_pack_bf16x2(p10, p11);
        }
        sum0 += __shfl_xor_sync(0xffffffffu, sum0, 1);
        sum0 += __shfl_xor_sync(0xffffffffu, sum0, 2);
        sum1 += __shfl_xor_sync(0xffffffffu, sum1, 1);
        sum1 += __shfl_xor_sync(0xffffffffu, sum1, 2);
        l0 = l0 * alpha0 + sum0;
        l1 = l1 * alpha1 + sum1;
        m0 = mx0;
        m1 = mx1;

        __syncthreads();
        #pragma unroll
        for (int idx = tid; idx < 32 * d_f4; idx += 128) {
            int kr = idx / d_f4;
            int c4 = idx % d_f4;
            int gk = kb + kr;
            if (gk < Tk) {
                float4 vv = __ldg(reinterpret_cast<const float4 *>(V + (((size_t)bi * Tk + gk) * Hkv + hkv) * HD + c4 * 4));
                sm_KT[kr][2 * c4 + 0] = d_pack_bf16x2(vv.x, vv.y);
                sm_KT[kr][2 * c4 + 1] = d_pack_bf16x2(vv.z, vv.w);
            } else {
                sm_KT[kr][2 * c4 + 0] = 0u;
                sm_KT[kr][2 * c4 + 1] = 0u;
            }
        }
        __syncthreads();

        #pragma unroll
        for (int idx = tid; idx < d_u32 * 16; idx += 128) {
            int c2 = idx >> 4;
            int k2 = idx & 15;
            uint32_t u0 = sm_KT[2 * k2 + 0][c2];
            uint32_t u1 = sm_KT[2 * k2 + 1][c2];
            sm_VT[2 * c2 + 0][k2] = (u0 & 0xFFFFu) | (u1 << 16);
            sm_VT[2 * c2 + 1][k2] = (u0 >> 16)     | (u1 & 0xFFFF0000u);
        }
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 2; ks++) {
            int kc = ks * 8;
            uint32_t a0 = sm_P[wr0][kc + tid4];
            uint32_t a1 = sm_P[wr1][kc + tid4];
            uint32_t a2 = sm_P[wr0][kc + 4 + tid4];
            uint32_t a3 = sm_P[wr1][kc + 4 + tid4];
            #pragma unroll
            for (int dt = 0; dt < d_tiles; dt++) {
                int dr = dt * 8 + gid;
                uint32_t b0 = sm_VT[dr][kc + tid4];
                uint32_t b1 = sm_VT[dr][kc + 4 + tid4];
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(o_acc[dt][0]), "=f"(o_acc[dt][1]), "=f"(o_acc[dt][2]), "=f"(o_acc[dt][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
                      "r"(b0), "r"(b1),
                      "f"(o_acc[dt][0]), "f"(o_acc[dt][1]), "f"(o_acc[dt][2]), "f"(o_acc[dt][3])
                );
            }
        }
        __syncthreads();
    }

    float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    #pragma unroll
    for (int dt = 0; dt < d_tiles; dt++) {
        int d0 = dt * 8 + 2 * tid4 + 0;
        int d1 = d0 + 1;
        if (q_row0 < Tq) {
            float *op0 = O + (((size_t)bi * Tq + q_row0) * Hq + hq) * HD;
            op0[d0] = o_acc[dt][0] * inv_l0;
            op0[d1] = o_acc[dt][1] * inv_l0;
        }
        if (q_row1 < Tq) {
            float *op1 = O + (((size_t)bi * Tq + q_row1) * Hq + hq) * HD;
            op1[d0] = o_acc[dt][2] * inv_l1;
            op1[d1] = o_acc[dt][3] * inv_l1;
        }
    }
#else
    (void)Q; (void)K; (void)V; (void)O; (void)B; (void)Tq; (void)Tk; (void)Hq; (void)Hkv; (void)scale; (void)is_causal;
#endif
}
#endif

/* Fused DiT `AdaLN-Zero` LayerNorm (no affine) + `(1 + scale) * LN(x) + shift` (`FP32` stats!) */
__global__ void k_hg_adaln_mod_f32(
    const float * __restrict__ x,     /* [B, T, D] */
    const float * __restrict__ scale, /* [B, D] or NULL */
    const float * __restrict__ shift, /* [B, D] or NULL */
    float * __restrict__ out,         /* [B, T, D] */
    int T, int D, float eps, int rms_only
) {
    int t = blockIdx.x, b = blockIdx.y, tid = threadIdx.x;
    if (t >= T) return;
    const float *xt = x + ((size_t)b * T + t) * D;
    float *yt       = out + ((size_t)b * T + t) * D;
    const float *sc = scale ? (scale + (size_t)b * D) : NULL;
    const float *sh = shift ? (shift + (size_t)b * D) : NULL;

    __shared__ float s_wsum[8];
    float mean = 0.0f;
    if (!rms_only) {
        float s1 = 0.0f;
        for (int d = tid; d < D; d += 256) s1 += xt[d];
        mean = d_block_sum256(s1, tid, s_wsum) * (1.0f / (float)D);
        __syncthreads();
    }
    float s2 = 0.0f;
    for (int d = tid; d < D; d += 256) {
        float v = xt[d] - mean;
        s2 += v * v;
    }
    float inv = rsqrtf(d_block_sum256(s2, tid, s_wsum) * (1.0f / (float)D) + eps);
    for (int d = tid; d < D; d += 256) {
        float nrm = (xt[d] - mean) * inv;
        float mul = sc ? (1.0f + sc[d]) : 1.0f;
        float add = sh ? sh[d] : 0.0f;
        yt[d] = nrm * mul + add;
    }
}

/* Fused `GroupNorm(num_groups)` + optional `SiLU` in `FP32` stats for 1D/2D/3D VAEs (`[B, C, S]`) */
__global__ void k_hg_groupnorm_silu_f32(
    const float * __restrict__ x,      /* [B, C, S] */
    const float * __restrict__ weight, /* [C] or NULL */
    const float * __restrict__ bias,   /* [C] or NULL */
    float * __restrict__ y,            /* [B, C, S] */
    int C, int S, int num_groups, float eps, int apply_silu
) {
    int g = blockIdx.x, b = blockIdx.y, tid = threadIdx.x;
    if (g >= num_groups) return;
    int c_per_g = C / num_groups;
    size_t g_elems = (size_t)c_per_g * (size_t)S;
    const float *xg = x + ((size_t)b * num_groups + g) * g_elems;
    float *yg       = y + ((size_t)b * num_groups + g) * g_elems;

    __shared__ float s_wsum[8];
    double s1 = 0.0;
    for (size_t i = tid; i < g_elems; i += 256) s1 += (double)xg[i];
    float mean = d_block_sum256((float)s1, tid, s_wsum) / (float)g_elems;
    __syncthreads();

    double s2 = 0.0;
    for (size_t i = tid; i < g_elems; i += 256) {
        float d = xg[i] - mean;
        s2 += (double)d * d;
    }
    float inv = rsqrtf(d_block_sum256((float)s2, tid, s_wsum) / (float)g_elems + eps);

    int c_base = g * c_per_g;
    for (size_t i = tid; i < g_elems; i += 256) {
        int c = c_base + (int)(i / (size_t)S);
        float v = (xg[i] - mean) * inv;
        if (weight) v *= weight[c];
        if (bias)   v += bias[c];
        if (apply_silu) v = v / (1.0f + expf(-v));
        yg[i] = v;
    }
}

extern "C" int hg_cuda_flash_attn_dev_f32(
    int dev, const float *d_Q, const float *d_K, const float *d_V, float *d_O,
    int B, int Tq, int Tk, int Hq, int Hkv, int hd, float scale, int is_causal
) {
#if !defined(__HIP_PLATFORM_AMD__)
    if ((hd != 64 && hd != 128) || B <= 0 || Tq <= 0 || Tk <= 0 || Hq <= 0 || Hkv <= 0) return 0;
    pthread_mutex_lock(&g_mu);
    ensure_init_locked();
    pthread_mutex_unlock(&g_mu);
    cudaSetDevice(dev);
    cudaStream_t st = g_st[dev];
    dim3 grid((unsigned int)((Tq + 63) / 64), (unsigned int)Hq, (unsigned int)B);
    if (hd == 64) {
        k_hg_flash_attn_tc_bf16<64><<<grid, 128, 0, st>>>(d_Q, d_K, d_V, d_O, B, Tq, Tk, Hq, Hkv, scale, is_causal);
    } else {
        k_hg_flash_attn_tc_bf16<128><<<grid, 128, 0, st>>>(d_Q, d_K, d_V, d_O, B, Tq, Tk, Hq, Hkv, scale, is_causal);
    }
    return cudaGetLastError() == cudaSuccess ? 1 : 0;
#else
    return 0;
#endif
}

/* ============================================================================================================
 * Sage-HG Non-Causal INT8 Tensor-Core FlashAttention-2 (`284 TOPS` IMMA Q@K^T + K-Mean Shift Invariance + BF16 P@V)
 * ============================================================================================================ */

__global__ void k_hg_sage_kmean(
    const float * __restrict__ K, /* [B, Tk, Hkv, hd] */
    float * __restrict__ k_mean,  /* [B * Hkv, hd] */
    int Tk, int Hkv, int hd
) {
    int d   = threadIdx.x; /* 0..hd-1 */
    int bh  = blockIdx.x;
    int bi  = bh / Hkv;
    int hkv = bh % Hkv;
    if (d >= hd) return;
    double acc = 0.0;
    const float *base = K + ((size_t)bi * Tk * Hkv + hkv) * hd + d;
    size_t stride = (size_t)Hkv * hd;
    for (int t = 0; t < Tk; t++) acc += (double)base[(size_t)t * stride];
    k_mean[(size_t)bh * hd + d] = (float)(acc / (double)Tk);
}

__global__ void k_hg_sage_quant_q(
    const float * __restrict__ Q, /* [B, Tq, Hq, hd] */
    int8_t * __restrict__ Q_i8,   /* [B * Hq, Tq, hd] */
    float  * __restrict__ Q_sc,   /* [B * Hq, Tq] */
    int Tq, int Hq, int hd, float attn_scale
) {
    int t  = blockIdx.x;
    int bh = blockIdx.y;
    int d  = threadIdx.x; /* 128 threads */
    if (t >= Tq || d >= hd) return;
    int bi = bh / Hq, hq = bh % Hq;
    float v = Q[(((size_t)bi * Tq + t) * Hq + hq) * hd + d];
    __shared__ float s_wmax[4];
    float mx = d_block_max128(fabsf(v), d, s_wmax);
    float sc = (mx > 1e-12f) ? ((mx / 127.0f) * attn_scale) : 0.0f;
    float inv = (mx > 1e-12f) ? (127.0f / mx) : 0.0f;
    if (d == 0) Q_sc[(size_t)bh * Tq + t] = sc;
    Q_i8[((size_t)bh * Tq + t) * hd + d] = (int8_t)rintf(fminf(127.0f, fmaxf(-127.0f, v * inv)));
}

__global__ void k_hg_sage_quant_kv(
    const float * __restrict__ K,      /* [B, Tk, Hkv, hd] */
    const float * __restrict__ V,      /* [B, Tk, Hkv, hd] */
    const float * __restrict__ k_mean, /* [B * Hkv, hd] */
    int8_t   * __restrict__ K_i8,      /* [B * Hkv, Tk, hd] */
    float    * __restrict__ K_sc,      /* [B * Hkv, Tk] */
    uint16_t * __restrict__ V_bf16,    /* [B * Hkv, Tk, hd] */
    int Tk, int Hkv, int hd
) {
    int t  = blockIdx.x;
    int bh = blockIdx.y;
    int d  = threadIdx.x; /* 128 threads */
    if (t >= Tk || d >= hd) return;
    int bi = bh / Hkv, hkv = bh % Hkv;
    size_t in_idx  = (((size_t)bi * Tk + t) * Hkv + hkv) * hd + d;
    size_t out_idx = ((size_t)bh * Tk + t) * hd + d;
    float kv = K[in_idx] - k_mean[(size_t)bh * hd + d];
    float vv = V[in_idx];
    __shared__ float s_wmax[4];
    float mx = d_block_max128(fabsf(kv), d, s_wmax);
    if (d == 0) K_sc[(size_t)bh * Tk + t] = (mx > 1e-12f) ? (mx / 127.0f) : 0.0f;
    float inv = (mx > 1e-12f) ? (127.0f / mx) : 0.0f;
    K_i8[out_idx]   = (int8_t)rintf(fminf(127.0f, fmaxf(-127.0f, kv * inv)));
    V_bf16[out_idx] = d_f32_to_bf16_rne(vv);
}

#if !defined(__HIP_PLATFORM_AMD__)
template <int HD>
__global__ __launch_bounds__(128, 2) void k_hg_sage_fa2_imma64(
    const int8_t   * __restrict__ Q_i8,   /* [B * Hq, Tq, HD] */
    const float    * __restrict__ Q_sc,   /* [B * Hq, Tq] */
    const int8_t   * __restrict__ K_i8,   /* [B * Hkv, Tk, HD] */
    const float    * __restrict__ K_sc,   /* [B * Hkv, Tk] */
    const uint16_t * __restrict__ V_bf16, /* [B * Hkv, Tk, HD] */
    float          * __restrict__ O,      /* [B, Tq, Hq, HD] */
    int B, int Tq, int Tk, int Hq, int Hkv, int is_causal
) {
#if __CUDA_ARCH__ >= 800
    constexpr int k_i32   = HD >> 2;  /* 16 or 32 */
    constexpr int k_i4    = HD >> 4;  /* 4 or 8 */
    constexpr int k_imma  = HD >> 5;  /* 2 or 4 (`k32` steps!) */
    constexpr int v_u32   = HD >> 1;  /* 32 or 64 */
    constexpr int v_i4    = HD >> 3;  /* 8 or 16 (`int4` = `8` bf16s!) */
    constexpr int d_tiles = HD >> 3;  /* 8 or 16 */

    int qb = blockIdx.x * 64;
    int hq = blockIdx.y;
    int bi = blockIdx.z;
    if (qb >= Tq || hq >= Hq || bi >= B) return;

    int bh_q  = bi * Hq + hq;
    int bh_kv = bi * Hkv + (hq / (Hq / Hkv));
    int tid   = threadIdx.x; /* 0..127 */
    int wid   = tid >> 5;    /* 0..3 */
    int lane  = tid & 31;
    int gid   = lane >> 2;   /* 0..7 */
    int tid4  = lane & 3;    /* 0..3 */

    __shared__ uint32_t sm_Qi[64][k_i32 + 1];
    __shared__ float    sm_Qs[64];
    __shared__ float    sm_Ks[64];
    __shared__ union {
        uint32_t Ki[64][k_i32 + 1];
        uint32_t Vb_half[32][v_u32 + 2];
    } sm_KV;
    __shared__ uint32_t sm_VT[HD][34];
    __shared__ uint32_t sm_P[64][34];

    const int8_t   *q_base  = Q_i8   + (size_t)bh_q  * Tq * HD;
    const float    *qs_base = Q_sc   + (size_t)bh_q  * Tq;
    const int8_t   *k_base  = K_i8   + (size_t)bh_kv * Tk * HD;
    const float    *ks_base = K_sc   + (size_t)bh_kv * Tk;
    const uint16_t *v_base  = V_bf16 + (size_t)bh_kv * Tk * HD;

    /* Load Q_i8 `[64, HD]` + Q_sc `[64]` once */
    #pragma unroll
    for (int idx = tid; idx < 64 * k_i4; idx += 128) {
        int qr = idx / k_i4;
        int c4 = (idx % k_i4) << 2;
        int gq = qb + qr;
        if (gq < Tq) {
            int4 qv = __ldg(reinterpret_cast<const int4 *>(q_base + (size_t)gq * HD + c4 * 4));
            sm_Qi[qr][c4 + 0] = (uint32_t)qv.x; sm_Qi[qr][c4 + 1] = (uint32_t)qv.y;
            sm_Qi[qr][c4 + 2] = (uint32_t)qv.z; sm_Qi[qr][c4 + 3] = (uint32_t)qv.w;
        } else {
            sm_Qi[qr][c4 + 0] = 0u; sm_Qi[qr][c4 + 1] = 0u;
            sm_Qi[qr][c4 + 2] = 0u; sm_Qi[qr][c4 + 3] = 0u;
        }
    }
    if (tid < 64) sm_Qs[tid] = (qb + tid < Tq) ? qs_base[qb + tid] : 0.0f;
    __syncthreads();

    int wr0 = wid * 16 + gid;
    int wr1 = wr0 + 8;
    int q_row0 = qb + wr0;
    int q_row1 = qb + wr1;
    float qs0 = sm_Qs[wr0];
    float qs1 = sm_Qs[wr1];

    float m0 = -1e30f, m1 = -1e30f;
    float l0 = 0.0f,   l1 = 0.0f;
    float o_acc[d_tiles][4];
    #pragma unroll
    for (int dt = 0; dt < d_tiles; dt++) {
        o_acc[dt][0] = 0.0f; o_acc[dt][1] = 0.0f;
        o_acc[dt][2] = 0.0f; o_acc[dt][3] = 0.0f;
    }

    int kv_end = is_causal ? ((qb + 64 < Tk) ? (qb + 64) : Tk) : Tk;

    for (int kb = 0; kb < kv_end; kb += 64) {
        /* 1. Coalesced `int4` load of `K_i8` `[64, HD]` (`Bc = 64`!) */
        #pragma unroll
        for (int idx = tid; idx < 64 * k_i4; idx += 128) {
            int kr = idx / k_i4;
            int c4 = (idx % k_i4) << 2;
            int gk = kb + kr;
            if (gk < Tk) {
                int4 kv = __ldg(reinterpret_cast<const int4 *>(k_base + (size_t)gk * HD + c4 * 4));
                sm_KV.Ki[kr][c4 + 0] = (uint32_t)kv.x; sm_KV.Ki[kr][c4 + 1] = (uint32_t)kv.y;
                sm_KV.Ki[kr][c4 + 2] = (uint32_t)kv.z; sm_KV.Ki[kr][c4 + 3] = (uint32_t)kv.w;
            } else {
                sm_KV.Ki[kr][c4 + 0] = 0u; sm_KV.Ki[kr][c4 + 1] = 0u;
                sm_KV.Ki[kr][c4 + 2] = 0u; sm_KV.Ki[kr][c4 + 3] = 0u;
            }
        }
        if (tid < 64) sm_Ks[tid] = (kb + tid < Tk) ? ks_base[kb + tid] : 0.0f;
        __syncthreads();

        /* 2. `Q_i8 @ K_i8^T` (`16 x 64` = `8` `n8` tiles) via `k_imma` steps of `m16n8k32.s8` (`284 TOPS`!) */
        int i_acc[8][4];
        #pragma unroll
        for (int nt = 0; nt < 8; nt++) {
            i_acc[nt][0] = 0; i_acc[nt][1] = 0;
            i_acc[nt][2] = 0; i_acc[nt][3] = 0;
        }
        #pragma unroll
        for (int ks = 0; ks < k_imma; ks++) {
            int kc = ks * 8;
            uint32_t a0 = sm_Qi[wr0][kc + tid4];
            uint32_t a1 = sm_Qi[wr1][kc + tid4];
            uint32_t a2 = sm_Qi[wr0][kc + 4 + tid4];
            uint32_t a3 = sm_Qi[wr1][kc + 4 + tid4];
            #pragma unroll
            for (int nt = 0; nt < 8; nt++) {
                int kr = nt * 8 + gid;
                uint32_t b0 = sm_KV.Ki[kr][kc + tid4];
                uint32_t b1 = sm_KV.Ki[kr][kc + 4 + tid4];
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=r"(i_acc[nt][0]), "=r"(i_acc[nt][1]), "=r"(i_acc[nt][2]), "=r"(i_acc[nt][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
                      "r"(b0), "r"(b1),
                      "r"(i_acc[nt][0]), "r"(i_acc[nt][1]), "r"(i_acc[nt][2]), "r"(i_acc[nt][3])
                );
            }
        }

        /* 3. Magic `0x4B400000` dequant + online FP32 softmax across `64` keys */
        float s_f[8][4];
        float mx0 = m0, mx1 = m1;
        #pragma unroll
        for (int nt = 0; nt < 8; nt++) {
            int lk0 = nt * 8 + 2 * tid4 + 0;
            int lk1 = lk0 + 1;
            int gk0 = kb + lk0, gk1 = kb + lk1;
            float ks0 = sm_Ks[lk0], ks1 = sm_Ks[lk1];
            float f00 = (__int_as_float(i_acc[nt][0] + 0x4B400000) - 12582912.0f) * (qs0 * ks0);
            float f01 = (__int_as_float(i_acc[nt][1] + 0x4B400000) - 12582912.0f) * (qs0 * ks1);
            float f10 = (__int_as_float(i_acc[nt][2] + 0x4B400000) - 12582912.0f) * (qs1 * ks0);
            float f11 = (__int_as_float(i_acc[nt][3] + 0x4B400000) - 12582912.0f) * (qs1 * ks1);
            s_f[nt][0] = (gk0 < Tk && (!is_causal || gk0 <= q_row0)) ? f00 : -1e30f;
            s_f[nt][1] = (gk1 < Tk && (!is_causal || gk1 <= q_row0)) ? f01 : -1e30f;
            s_f[nt][2] = (gk0 < Tk && (!is_causal || gk0 <= q_row1)) ? f10 : -1e30f;
            s_f[nt][3] = (gk1 < Tk && (!is_causal || gk1 <= q_row1)) ? f11 : -1e30f;
            mx0 = fmaxf(mx0, fmaxf(s_f[nt][0], s_f[nt][1]));
            mx1 = fmaxf(mx1, fmaxf(s_f[nt][2], s_f[nt][3]));
        }
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));

        float alpha0 = expf(m0 - mx0);
        float alpha1 = expf(m1 - mx1);
        #pragma unroll
        for (int dt = 0; dt < d_tiles; dt++) {
            o_acc[dt][0] *= alpha0; o_acc[dt][1] *= alpha0;
            o_acc[dt][2] *= alpha1; o_acc[dt][3] *= alpha1;
        }

        float sum0 = 0.0f, sum1 = 0.0f;
        #pragma unroll
        for (int nt = 0; nt < 8; nt++) {
            float p00 = (mx0 > -1e29f) ? expf(s_f[nt][0] - mx0) : 0.0f;
            float p01 = (mx0 > -1e29f) ? expf(s_f[nt][1] - mx0) : 0.0f;
            float p10 = (mx1 > -1e29f) ? expf(s_f[nt][2] - mx1) : 0.0f;
            float p11 = (mx1 > -1e29f) ? expf(s_f[nt][3] - mx1) : 0.0f;
            sum0 += p00 + p01;
            sum1 += p10 + p11;
            sm_P[wr0][nt * 4 + tid4] = d_pack_bf16x2(p00, p01);
            sm_P[wr1][nt * 4 + tid4] = d_pack_bf16x2(p10, p11);
        }
        sum0 += __shfl_xor_sync(0xffffffffu, sum0, 1);
        sum0 += __shfl_xor_sync(0xffffffffu, sum0, 2);
        sum1 += __shfl_xor_sync(0xffffffffu, sum1, 1);
        sum1 += __shfl_xor_sync(0xffffffffu, sum1, 2);
        l0 = l0 * alpha0 + sum0;
        l1 = l1 * alpha1 + sum1;
        m0 = mx0;
        m1 = mx1;
        __syncthreads();

        /* 4. Coalesced `int4` (`8 x bf16`) load of `V_bf16` `[64, HD]` in two 32-row halves -> `sm_VT[HD][32]` */
        #pragma unroll
        for (int half_v = 0; half_v < 2; half_v++) {
            int k_sub = half_v * 32;
            #pragma unroll
            for (int idx = tid; idx < 32 * v_i4; idx += 128) {
                int kr = idx / v_i4;
                int c4 = (idx % v_i4) << 2;
                int gk = kb + k_sub + kr;
                if (gk < Tk) {
                    int4 vv = __ldg(reinterpret_cast<const int4 *>(v_base + (size_t)gk * HD + c4 * 2));
                    sm_KV.Vb_half[kr][c4 + 0] = (uint32_t)vv.x; sm_KV.Vb_half[kr][c4 + 1] = (uint32_t)vv.y;
                    sm_KV.Vb_half[kr][c4 + 2] = (uint32_t)vv.z; sm_KV.Vb_half[kr][c4 + 3] = (uint32_t)vv.w;
                } else {
                    sm_KV.Vb_half[kr][c4 + 0] = 0u; sm_KV.Vb_half[kr][c4 + 1] = 0u;
                    sm_KV.Vb_half[kr][c4 + 2] = 0u; sm_KV.Vb_half[kr][c4 + 3] = 0u;
                }
            }
            __syncthreads();

            #pragma unroll
            for (int idx = tid; idx < v_u32 * 16; idx += 128) {
                int c2 = idx >> 4;
                int k2 = idx & 15;
                uint32_t u0 = sm_KV.Vb_half[2 * k2 + 0][c2];
                uint32_t u1 = sm_KV.Vb_half[2 * k2 + 1][c2];
                sm_VT[2 * c2 + 0][half_v * 16 + k2] = (u0 & 0xFFFFu) | (u1 << 16);
                sm_VT[2 * c2 + 1][half_v * 16 + k2] = (u0 >> 16)     | (u1 & 0xFFFF0000u);
            }
            __syncthreads();
        }

        /* 5. `P @ V` (`16 x HD` per warp) via `4` `k16` steps of `m16n8k16.bf16` */
        #pragma unroll
        for (int ks = 0; ks < 4; ks++) {
            int kc = ks * 8;
            uint32_t a0 = sm_P[wr0][kc + tid4];
            uint32_t a1 = sm_P[wr1][kc + tid4];
            uint32_t a2 = sm_P[wr0][kc + 4 + tid4];
            uint32_t a3 = sm_P[wr1][kc + 4 + tid4];
            #pragma unroll
            for (int dt = 0; dt < d_tiles; dt++) {
                int dr = dt * 8 + gid;
                uint32_t b0 = sm_VT[dr][kc + tid4];
                uint32_t b1 = sm_VT[dr][kc + 4 + tid4];
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(o_acc[dt][0]), "=f"(o_acc[dt][1]), "=f"(o_acc[dt][2]), "=f"(o_acc[dt][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
                      "r"(b0), "r"(b1),
                      "f"(o_acc[dt][0]), "f"(o_acc[dt][1]), "f"(o_acc[dt][2]), "f"(o_acc[dt][3])
                );
            }
        }
        __syncthreads();
    }

    float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    #pragma unroll
    for (int dt = 0; dt < d_tiles; dt++) {
        int d0 = dt * 8 + 2 * tid4 + 0;
        int d1 = d0 + 1;
        if (q_row0 < Tq) {
            float *op0 = O + (((size_t)bi * Tq + q_row0) * Hq + hq) * HD;
            op0[d0] = o_acc[dt][0] * inv_l0;
            op0[d1] = o_acc[dt][1] * inv_l0;
        }
        if (q_row1 < Tq) {
            float *op1 = O + (((size_t)bi * Tq + q_row1) * Hq + hq) * HD;
            op1[d0] = o_acc[dt][2] * inv_l1;
            op1[d1] = o_acc[dt][3] * inv_l1;
        }
    }
#else
    (void)Q_i8; (void)Q_sc; (void)K_i8; (void)K_sc; (void)V_bf16; (void)O;
    (void)B; (void)Tq; (void)Tk; (void)Hq; (void)Hkv; (void)is_causal;
#endif
}
#endif

typedef struct {
    size_t    q_cap, kv_cap;
    float    *d_kmean, *d_qsc, *d_ksc;
    int8_t   *d_qi8, *d_ki8;
    uint16_t *d_vbf;
} hg_sage_ws_t;

static hg_sage_ws_t g_sage_ws[8];

extern "C" int hg_cuda_sage_flash_attn_dev_f32(
    int dev, const float *d_Q, const float *d_K, const float *d_V, float *d_O,
    int B, int Tq, int Tk, int Hq, int Hkv, int hd, float scale, int is_causal
) {
#if !defined(__HIP_PLATFORM_AMD__)
    if ((hd != 64 && hd != 128) || B <= 0 || Tq <= 0 || Tk <= 0 || Hq <= 0 || Hkv <= 0 || dev < 0 || dev >= 8) return 0;
    pthread_mutex_lock(&g_mu);
    ensure_init_locked();
    pthread_mutex_unlock(&g_mu);

    cudaSetDevice(dev);
    cudaStream_t st = g_st[dev];
    hg_sage_ws_t *W = &g_sage_ws[dev];
    size_t q_need  = (size_t)B * Hq * Tq * hd;
    size_t kv_need = (size_t)B * Hkv * Tk * hd;
    if (q_need > W->q_cap) {
        if (W->d_qi8) cudaFree(W->d_qi8);
        if (W->d_qsc) cudaFree(W->d_qsc);
        size_t qc = q_need + (q_need >> 2);
        if (cudaMalloc(&W->d_qi8, qc) != cudaSuccess ||
            cudaMalloc(&W->d_qsc, (qc / 64u + 256u) * sizeof(float)) != cudaSuccess) return 0;
        W->q_cap = qc;
    }
    if (kv_need > W->kv_cap) {
        if (W->d_ki8) cudaFree(W->d_ki8);
        if (W->d_ksc) cudaFree(W->d_ksc);
        if (W->d_vbf) cudaFree(W->d_vbf);
        if (W->d_kmean) cudaFree(W->d_kmean);
        size_t kvc = kv_need + (kv_need >> 2);
        if (cudaMalloc(&W->d_ki8,   kvc) != cudaSuccess ||
            cudaMalloc(&W->d_ksc,   (kvc / 64u + 256u) * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&W->d_vbf,   kvc * sizeof(uint16_t)) != cudaSuccess ||
            cudaMalloc(&W->d_kmean, 4096u * 128u * sizeof(float)) != cudaSuccess) return 0;
        W->kv_cap = kvc;
    }

    int bh_q = B * Hq, bh_kv = B * Hkv;
    k_hg_sage_kmean<<<(unsigned int)bh_kv, (unsigned int)hd, 0, st>>>(d_K, W->d_kmean, Tk, Hkv, hd);
    k_hg_sage_quant_q<<<dim3((unsigned int)Tq, (unsigned int)bh_q), 128, 0, st>>>(d_Q, W->d_qi8, W->d_qsc, Tq, Hq, hd, scale);
    k_hg_sage_quant_kv<<<dim3((unsigned int)Tk, (unsigned int)bh_kv), 128, 0, st>>>(
        d_K, d_V, W->d_kmean, W->d_ki8, W->d_ksc, W->d_vbf, Tk, Hkv, hd
    );

    dim3 grid((unsigned int)((Tq + 63) / 64), (unsigned int)Hq, (unsigned int)B);
    if (hd == 64) {
        k_hg_sage_fa2_imma64<64><<<grid, 128, 0, st>>>(W->d_qi8, W->d_qsc, W->d_ki8, W->d_ksc, W->d_vbf, d_O, B, Tq, Tk, Hq, Hkv, is_causal);
    } else {
        k_hg_sage_fa2_imma64<128><<<grid, 128, 0, st>>>(W->d_qi8, W->d_qsc, W->d_ki8, W->d_ksc, W->d_vbf, d_O, B, Tq, Tk, Hq, Hkv, is_causal);
    }
    return cudaGetLastError() == cudaSuccess ? 1 : 0;
#else
    return 0;
#endif
}

extern "C" int hg_cuda_adaln_dev_f32(
    int dev, const float *d_x, const float *d_scale, const float *d_shift, float *d_out,
    int B, int T, int D, float eps, int rms_only
) {
    pthread_mutex_lock(&g_mu);
    ensure_init_locked();
    pthread_mutex_unlock(&g_mu);
    cudaSetDevice(dev);
    k_hg_adaln_mod_f32<<<dim3((unsigned int)T, (unsigned int)B), 256, 0, g_st[dev]>>>(
        d_x, d_scale, d_shift, d_out, T, D, eps, rms_only
    );
    return cudaGetLastError() == cudaSuccess ? 1 : 0;
}

extern "C" int hg_cuda_groupnorm_silu_dev_f32(
    int dev, const float *d_x, const float *d_w, const float *d_b, float *d_y,
    int B, int C, int S, int num_groups, float eps, int apply_silu
) {
    pthread_mutex_lock(&g_mu);
    ensure_init_locked();
    pthread_mutex_unlock(&g_mu);
    cudaSetDevice(dev);
    k_hg_groupnorm_silu_f32<<<dim3((unsigned int)num_groups, (unsigned int)B), 256, 0, g_st[dev]>>>(
        d_x, d_w, d_b, d_y, C, S, num_groups, eps, apply_silu
    );
    return cudaGetLastError() == cudaSuccess ? 1 : 0;
}

typedef struct {
    int       dev, bits, R_orig, K_orig, R_pad, K_pad;
    float    *d_pre_diag, *d_bias;
    uint16_t *d_scales, *d_bias_bf16, *d_bias_f16;
    uint8_t  *d_tiles;
} hg_media_mat_t;

extern "C" void *hg_cuda_media_upload_mat(
    int dev, const uint8_t *h_tiles, const uint16_t *h_scales, const float *h_pre_diag, const float *h_bias,
    int R_orig, int R_pad, int K_pad, int bits, const uint8_t *h_lut16_u8
) {
    pthread_mutex_lock(&g_mu);
    ensure_init_locked();
    pthread_mutex_unlock(&g_mu);
    cudaSetDevice(dev);
    hg_media_mat_t *M = (hg_media_mat_t *)calloc(1, sizeof(hg_media_mat_t));
    if (!M) return NULL;
    M->dev = dev; M->bits = bits; M->R_orig = R_orig; M->K_orig = K_pad; M->R_pad = R_pad; M->K_pad = K_pad;
    size_t nb = (size_t)(K_pad >> 7);
    size_t bstride = (bits == 8) ? 2048u : ((bits == 2) ? 512u : 1024u);
    size_t pd_b = (size_t)K_pad * sizeof(float);
    size_t sc_b = (size_t)R_pad * nb * sizeof(uint16_t);
    size_t tl_b = (size_t)(R_pad >> 4) * nb * bstride;
    if (cudaMalloc(&M->d_pre_diag, pd_b) != cudaSuccess ||
        cudaMalloc(&M->d_scales,   sc_b) != cudaSuccess ||
        cudaMalloc(&M->d_tiles,    tl_b) != cudaSuccess) {
        if (M->d_pre_diag) cudaFree(M->d_pre_diag);
        if (M->d_scales) cudaFree(M->d_scales);
        if (M->d_tiles) cudaFree(M->d_tiles);
        free(M);
        return NULL;
    }
    cudaMemcpy(M->d_pre_diag, h_pre_diag, pd_b, cudaMemcpyHostToDevice);
    cudaMemcpy(M->d_scales,   h_scales,   sc_b, cudaMemcpyHostToDevice);
    cudaMemcpy(M->d_tiles,    h_tiles,    tl_b, cudaMemcpyHostToDevice);
    if (h_bias) {
        cudaMalloc(&M->d_bias,      (size_t)R_orig * sizeof(float));
        cudaMalloc(&M->d_bias_bf16, (size_t)R_orig * sizeof(uint16_t));
        cudaMemcpy(M->d_bias, h_bias, (size_t)R_orig * sizeof(float), cudaMemcpyHostToDevice);
        uint16_t *hb16 = (uint16_t *)malloc((size_t)R_orig * sizeof(uint16_t));
        for (int i = 0; i < R_orig; i++) {
            uint32_t u; memcpy(&u, &h_bias[i], 4);
            if ((u & 0x7FFFFFFFu) <= 0x7F800000u) u += 0x7FFFu + ((u >> 16) & 1u);
            hb16[i] = (uint16_t)(u >> 16);
        }
        cudaMemcpy(M->d_bias_bf16, hb16, (size_t)R_orig * sizeof(uint16_t), cudaMemcpyHostToDevice);
        free(hb16);
    }
    if (h_lut16_u8) {
        int8_t ls8[16];
        for (int i = 0; i < 16; i++) ls8[i] = (int8_t)((int)h_lut16_u8[i] - 128);
        cudaMemcpyToSymbol(c_lut16_acc, ls8, 16);
    }
    return M;
}

extern "C" int hg_cuda_media_gemm_stream(
    void *raw_m, uint64_t stream_u64, int dtype_code, const void *d_x, void *d_y, int T, int K_orig
) {
    if (!raw_m || !d_x || !d_y || T <= 0) return 0;
    hg_media_mat_t *M = (hg_media_mat_t *)raw_m;
    const void *b_ptr = (dtype_code == 2) ? (const void *)M->d_bias_bf16 : (const void *)M->d_bias;
    return hg_cuda_device_linear(
        M->dev, stream_u64, dtype_code, d_x, M->d_pre_diag, M->d_tiles, M->d_scales,
        b_ptr, d_y, T, M->R_orig, (K_orig > 0 ? K_orig : M->K_pad), M->R_pad, M->K_pad, M->bits
    );
}

extern "C" void hg_cuda_media_free_mat(void *raw_m) {
    if (!raw_m) return;
    hg_media_mat_t *M = (hg_media_mat_t *)raw_m;
    cudaSetDevice(M->dev);
    if (M->d_pre_diag) cudaFree(M->d_pre_diag);
    if (M->d_scales) cudaFree(M->d_scales);
    if (M->d_tiles) cudaFree(M->d_tiles);
    if (M->d_bias) cudaFree(M->d_bias);
    if (M->d_bias_bf16) cudaFree(M->d_bias_bf16);
    free(M);
}

extern "C" int hg_cuda_media_gemm_dev_f32(
    void *raw_m, const float *d_x, float *d_y, int T, int8_t *d_scratch_xq, float *d_scratch_xsc
) {
    if (!raw_m || !d_x || !d_y || T <= 0) return 0;
    hg_media_mat_t *M = (hg_media_mat_t *)raw_m;
    cudaSetDevice(M->dev);
    cudaStream_t st = g_st[M->dev];
    int nb = M->K_pad >> 7;
    k_hg_int32_rot_quant<<<dim3((unsigned int)nb, (unsigned int)T), 128, 0, st>>>(
        d_x, M->d_pre_diag, T, M->K_pad, d_scratch_xq, d_scratch_xsc
    );
    launch_dev_hg_16r(
        M->d_tiles, M->d_scales, M->d_bias, M->R_orig, M->R_pad, M->K_pad, M->bits, 0,
        d_scratch_xq, d_scratch_xsc, d_y, T, st
    );
    return cudaGetLastError() == cudaSuccess ? 1 : 0;
}

extern "C" cudaStream_t hg_cuda_get_device_stream(int dev) {
    pthread_mutex_lock(&g_mu);
    ensure_init_locked();
    pthread_mutex_unlock(&g_mu);
    return g_st[dev];
}





