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
#define cudaFreeHost            hipHostFree
#define cudaMemset              hipMemset
#define cudaMemsetAsync         hipMemsetAsync
#define cudaMemcpy              hipMemcpy
#define cudaMemcpyAsync         hipMemcpyAsync
#define cudaMemcpyToSymbol(s, src, cnt) hipMemcpyToSymbol(HIP_SYMBOL(s), (src), (cnt))
#define cudaMemcpyHostToDevice  hipMemcpyHostToDevice
#define cudaMemcpyDeviceToHost  hipMemcpyDeviceToHost
#define cudaSetDevice           hipSetDevice
#define cudaGetDeviceCount      hipGetDeviceCount
#define cudaMemGetInfo          hipMemGetInfo
#define cudaStreamCreate        hipStreamCreate
#define cudaStreamSynchronize   hipStreamSynchronize
#define cudaDeviceSynchronize   hipDeviceSynchronize
#define cudaGetLastError        hipGetLastError
#define d_shfl_16(v, src)       __shfl((v), (src), 16)
#define d_shfl_xor_16(v)        __shfl_xor((v), 16, 32)
#define d_sync_subwarp()        __syncthreads()
__device__ __forceinline__ int d_dp4a(int a, int b, int c) {
    const int8_t *pa = reinterpret_cast<const int8_t *>(&a);
    const int8_t *pb = reinterpret_cast<const int8_t *>(&b);
    return c + (int)pa[0] * (int)pb[0] + (int)pa[1] * (int)pb[1] + (int)pa[2] * (int)pb[2] + (int)pa[3] * (int)pb[3];
}
#else
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#define d_shfl_16(v, src)       __shfl_sync(0xffffffffu, (v), (src), 16)
#define d_shfl_xor_16(v)        __shfl_xor_sync(0xffffffffu, (v), 16)
#define d_sync_subwarp()        __syncwarp(0x0000ffffu)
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

    __shared__ float s_abs[128];
    __shared__ int32_t s_rot[128];
    __shared__ int32_t s_rmax[128];

    float val = hid[(size_t)p * K_dn + b * 128 + tid] * pre_diag[b * 128 + tid];
    s_abs[tid] = fabsf(val);
    __syncthreads();
    for (int st = 64; st > 0; st >>= 1) {
        if (tid < st && s_abs[tid + st] > s_abs[tid]) s_abs[tid] = s_abs[tid + st];
        __syncthreads();
    }
    float max_abs = s_abs[0];
    if (max_abs < 1e-12f) {
        if (tid == 0) Z_sc[p * nb + b] = 0.0f;
        Z_q[(size_t)p * K_dn + b * 128 + tid] = 0;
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
        if (tid == 0) Z_sc[p * nb + b] = 0.0f;
        Z_q[(size_t)p * K_dn + b * 128 + tid] = 0;
    } else {
        if (tid == 0) Z_sc[p * nb + b] = (in_sc * (float)max_rot) * (0.08838834764831845f / 127.0f);
        Z_q[(size_t)p * K_dn + b * 128 + tid] = (int8_t)rintf(fminf(127.0f, fmaxf(-127.0f, (float)rv * (127.0f / (float)max_rot))));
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
    int tok  = pair_tok[p];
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
        atomicAdd(&out_sum[(size_t)tok * R_dn + rg * 16 + r], tot * pair_w[p]);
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

/* Best-Fit-Decreasing GPU selector: picks the GPU with the tightest sufficient free VRAM (`free > need + floor`)
 * so ~7 GiB Kimi Cold HG2 blocks pack 3-per-GPU cleanly without fragmenting across devices. */
static int pick_best_fit_gpu_locked(size_t need_b, size_t floor_b) {
    int best_dev = -1;
    size_t best_free = (size_t)-1;
    for (int a = 0; a < g_n_gpus; a++) {
        int dev = g_gpus[(g_rr_gpu + a) % g_n_gpus];
        cudaSetDevice(dev);
        size_t free_b = 0, tot_b = 0;
        if (cudaMemGetInfo(&free_b, &tot_b) == cudaSuccess && free_b > need_b + floor_b) {
            if (free_b < best_free) {
                best_free = free_b;
                best_dev = dev;
            }
        }
    }
    if (best_dev >= 0) g_rr_gpu = (g_rr_gpu + 1) % g_n_gpus;
    return best_dev;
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
    size_t bstride = (bits == 2) ? 512u : 1024u;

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
                    const int *xp = reinterpret_cast<const int *>(X_q + (size_t)(t_base + ti) * K_pad + b * 128);
                    acc[ti] = d_dp4a(wlo, __ldg(&xp[2 * s + 0]), acc[ti]);
                    acc[ti] = d_dp4a(whi, __ldg(&xp[2 * s + 1]), acc[ti]);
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
                    acc[ti] = d_dp4a(w0, __ldg(&xp[4 * s + 0]), acc[ti]);
                    acc[ti] = d_dp4a(w1, __ldg(&xp[4 * s + 1]), acc[ti]);
                    acc[ti] = d_dp4a(w2, __ldg(&xp[4 * s + 2]), acc[ti]);
                    acc[ti] = d_dp4a(w3, __ldg(&xp[4 * s + 3]), acc[ti]);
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
    if ((R_pad & 15) != 0 || (K_pad & 127) != 0 || (bits != 4 && bits != 2)) return 0;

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
    k_dev_hg_16r<<<dim3((unsigned int)(R_pad >> 4), (unsigned int)((T + 3) >> 2)), 256, 0, st>>>(
        d_tiles, d_scales, d_bias, R_orig, R_pad, K_pad, bits, dtype_code,
        g_dxq[dev], g_dxsc[dev], d_y, T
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
    __shared__ float s_mx[128];

    int col = b * 128 + tid;
    float xv = (col < K_orig) ? __ldg(&d_x[(size_t)t * (size_t)K_orig + (size_t)col]) : 0.0f;
    s_v[tid] = xv * __ldg(&d_pre_diag[col]);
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
    float rv = s_v[tid] * 0.08838834764831845f;
    s_mx[tid] = fabsf(rv);
    __syncthreads();
    for (int st = 64; st > 0; st >>= 1) {
        if (tid < st && s_mx[tid + st] > s_mx[tid]) s_mx[tid] = s_mx[tid + st];
        __syncthreads();
    }
    float mx = s_mx[0];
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
        k_hg_accel_16r<<<dim3(R >> 4, (T + 3) / 4), 256, 0, st>>>(
            d_tiles_ptr, d_scales_ptr, (int)R, (int)K, (int)bits,
            g_dxq[dev], g_dxsc[dev], g_dy[dev], T, act_mode
        );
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
        k_hg_accel_16r<<<dim3(R >> 4, (T + 3) / 4), 256, 0, st>>>(
            d_tiles_ptr, d_scales_ptr, (int)R, (int)K, (int)bits,
            g_dxq[dev], g_dxsc[dev], g_dy[dev], T, act_mode
        );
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

static struct {
    int              active;
    int              dev;
    int              max_seq;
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

    /* Persistent VRAM activation workspace */
    size_t   tok_cap, max_k_pad, max_r_pad, max_ffn;
    int     *d_ids, *d_argmax, *d_moe_ids;
    float   *d_x, *d_xn, *d_q, *d_k, *d_v, *d_qkv, *d_att_o, *d_proj_o;
    float   *d_gate, *d_up, *d_gu, *d_eout, *d_sho, *d_moe_w, *d_logits;
    int8_t  *d_xq;
    float   *d_xsc;
} g_uhg_gpu;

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
    s_v[tid] = val;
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
    uint32_t col = (uint32_t)b * 128u + (uint32_t)tid;
    if (col < D) {
        out_x[(size_t)t * D + col] = (s_v[tid] * 0.08838834764831845f * d_pre_diag[col]) * esc;
    }
}

__global__ void k_uhg_rmsnorm(
    const float * __restrict__ x, const float * __restrict__ w, float * __restrict__ out,
    int D, float eps, int add_one
) {
    int t = blockIdx.x, tid = threadIdx.x;
    const float *xt = x + (size_t)t * D;
    float *ot = out + (size_t)t * D;
    __shared__ double s_ss[256];
    double ss = 0.0;
    for (int i = tid; i < D; i += 256) {
        double v = (double)xt[i];
        ss += v * v;
    }
    s_ss[tid] = ss;
    __syncthreads();
    for (int st = 128; st > 0; st >>= 1) {
        if (tid < st) s_ss[tid] += s_ss[tid + st];
        __syncthreads();
    }
    float inv = 1.0f / sqrtf((float)(s_ss[0] / (double)D) + eps);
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

__global__ void k_uhg_qknorm_rope_kv(
    float * __restrict__ q_buf, float * __restrict__ k_buf, const float * __restrict__ v_buf,
    const float * __restrict__ q_norm, const float * __restrict__ k_norm, int per_head_norm,
    const float * __restrict__ inv_freq,
    uint16_t * __restrict__ k_cache, uint16_t * __restrict__ v_cache,
    int base_pos, int Hq, int Hkv, int hd, int rot_dim, int rope_style, float eps, int add_one
) {
    int h_all = blockIdx.x, t = blockIdx.y, tid = threadIdx.x; /* block = 128 */
    int is_k = (h_all >= Hq);
    int h = is_k ? (h_all - Hq) : h_all;
    float *vh = is_k ? (k_buf + ((size_t)t * Hkv + h) * hd) : (q_buf + ((size_t)t * Hq + h) * hd);
    const float *nw = is_k ? k_norm : q_norm;

    if (nw && per_head_norm) {
        __shared__ double s_ss[128];
        double ss = 0.0;
        for (int i = tid; i < hd; i += 128) { double v = (double)vh[i]; ss += v * v; }
        s_ss[tid] = ss;
        __syncthreads();
        for (int st = 64; st > 0; st >>= 1) { if (tid < st) s_ss[tid] += s_ss[tid + st]; __syncthreads(); }
        float inv = 1.0f / sqrtf((float)(s_ss[0] / (double)hd) + eps);
        for (int i = tid; i < hd; i += 128) {
            vh[i] = (vh[i] * inv) * (add_one ? (1.0f + nw[i]) : nw[i]);
        }
        __syncthreads();
    }

    int half = rot_dim >> 1;
    float pos = (float)(base_pos + t);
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
        int kv_dim = Hkv * hd;
        uint16_t *kc = k_cache + (size_t)(base_pos + t) * kv_dim + h * hd;
        uint16_t *vc = v_cache + (size_t)(base_pos + t) * kv_dim + h * hd;
        const float *vsrc = v_buf + ((size_t)t * Hkv + h) * hd;
        for (int i = tid; i < hd; i += 128) {
            kc[i] = d_f32_to_bf16_rne(vh[i]);
            vc[i] = d_f32_to_bf16_rne(vsrc[i]);
        }
    }
}

/* Online-Softmax FlashDecoding Causal GQA Attention (`O(1)` workspace, supports up to `hd <= 256` & `128K` ctx) */
__global__ void k_uhg_gqa_attn(
    const float * __restrict__ q_buf,
    const uint16_t * __restrict__ k_cache,
    const uint16_t * __restrict__ v_cache,
    float * __restrict__ att_o,
    int base_pos, int Hq, int Hkv, int hd, float sc, float acap
) {
    int h = blockIdx.x, t = blockIdx.y;
    int warp_id = threadIdx.x >> 5; /* 0..3 */
    int lane    = threadIdx.x & 31;
    int seq_len = base_pos + t + 1;
    int kv_mul  = Hq / Hkv;
    int kvh     = h / kv_mul;
    int kv_dim  = Hkv * hd;

    const float *qh = q_buf + ((size_t)t * Hq + h) * hd;
    float q_reg[8] = {0.f};
    float o_reg[8] = {0.f};
    for (int c = 0; c * 32 + lane < hd && c < 8; c++) {
        q_reg[c] = qh[c * 32 + lane];
    }

    float m_i = -1e30f;
    float l_i = 0.0f;

    for (int pos = warp_id; pos < seq_len; pos += 4) {
        const uint16_t *kh = k_cache + (size_t)pos * kv_dim + kvh * hd;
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
        const uint16_t *vh = v_cache + (size_t)pos * kv_dim + kvh * hd;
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
    __shared__ float s_mx[128];
    int col = b * 128 + tid;
    float xv = (col < K_orig) ? __ldg(&src[col]) : 0.0f;
    s_v[tid] = xv * __ldg(&M->d_pre_diag[col]);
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
    float rv = s_v[tid] * 0.08838834764831845f;
    s_mx[tid] = fabsf(rv);
    __syncthreads();
    for (int st = 64; st > 0; st >>= 1) {
        if (tid < st && s_mx[tid + st] > s_mx[tid]) s_mx[tid] = s_mx[tid + st];
        __syncthreads();
    }
    float mx = s_mx[0];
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
            if (accum_to_tok) {
                int t = pair / top_k;
                atomicAdd(&d_out[(size_t)t * R_orig + out_r], tot * d_moe_w[pair]);
            } else {
                d_out[(size_t)pair * R_orig + out_r] = tot;
            }
        }
    }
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

static int upload_dev_mat(const uhg_gpu_mat_t *src, dev_uhg_mat_t *dst) {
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
    if (src->k_pad > g_uhg_gpu.max_k_pad) g_uhg_gpu.max_k_pad = src->k_pad;
    if (src->r_pad > g_uhg_gpu.max_r_pad) g_uhg_gpu.max_r_pad = src->r_pad;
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

static void uhg_dev_linear(const dev_uhg_mat_t *M, const float *d_x, const float *d_bias, float *d_y, int T, cudaStream_t st) {
    int nb = (int)(M->k_pad >> 7);
    k_f32_rot_quant<<<dim3((unsigned int)nb, (unsigned int)T), 128, 0, st>>>(
        d_x, M->d_pre_diag, T, (int)M->k_orig, (int)M->k_pad, g_uhg_gpu.d_xq, g_uhg_gpu.d_xsc
    );
    k_dev_hg_16r<<<dim3((unsigned int)(M->r_pad >> 4), (unsigned int)((T + 3) >> 2)), 256, 0, st>>>(
        M->d_tiles, M->d_scales, d_bias, (int)M->r_orig, (int)M->r_pad, (int)M->k_pad, (int)M->bits, 0,
        g_uhg_gpu.d_xq, g_uhg_gpu.d_xsc, d_y, T
    );
}

static void uhg_dev_mlp(const dev_uhg_exp_t *ex, const float *d_in, float *d_out, int T, uint32_t ffn_d, cudaStream_t st) {
    int tot = T * (int)ffn_d;
    if (ex->gate_up.present) {
        uhg_dev_linear(&ex->gate_up, d_in, NULL, g_uhg_gpu.d_gu, T, st);
        k_uhg_fused_glu<<<(tot + 255) / 256, 256, 0, st>>>(g_uhg_gpu.d_gu, g_uhg_gpu.d_gate, T, (int)ffn_d, g_uhg_gpu.act_kind);
    } else {
        uhg_dev_linear(&ex->gate, d_in, NULL, g_uhg_gpu.d_gate, T, st);
        uhg_dev_linear(&ex->up,   d_in, NULL, g_uhg_gpu.d_up,   T, st);
        k_uhg_glu<<<(tot + 255) / 256, 256, 0, st>>>(g_uhg_gpu.d_gate, g_uhg_gpu.d_up, tot, g_uhg_gpu.act_kind);
    }
    uhg_dev_linear(&ex->down, g_uhg_gpu.d_gate, NULL, d_out, T, st);
}

extern "C" void hg_cuda_uhg_free(void) {
    if (!g_uhg_gpu.active && !g_uhg_gpu.layers) return;
    cudaSetDevice(g_uhg_gpu.dev);
    if (g_uhg_gpu.layers) {
        for (uint32_t l = 0; l < g_uhg_gpu.n_layers; l++) {
            dev_uhg_layer_t *L = &g_uhg_gpu.layers[l];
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
                for (uint32_t e = 0; e < g_uhg_gpu.n_experts; e++) {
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
        free(g_uhg_gpu.layers);
    }
    free_dev_mat(&g_uhg_gpu.embed_tokens);
    if (!g_uhg_gpu.tie_word_embeddings) free_dev_mat(&g_uhg_gpu.lm_head);
    if (g_uhg_gpu.d_inv_freq) cudaFree(g_uhg_gpu.d_inv_freq);
    if (g_uhg_gpu.d_final_norm) cudaFree(g_uhg_gpu.d_final_norm);
    if (g_uhg_gpu.d_lm_head_bias) cudaFree(g_uhg_gpu.d_lm_head_bias);
    if (g_uhg_gpu.d_ids) cudaFree(g_uhg_gpu.d_ids);
    if (g_uhg_gpu.d_argmax) cudaFree(g_uhg_gpu.d_argmax);
    if (g_uhg_gpu.d_moe_ids) cudaFree(g_uhg_gpu.d_moe_ids);
    if (g_uhg_gpu.d_x) cudaFree(g_uhg_gpu.d_x);
    if (g_uhg_gpu.d_xn) cudaFree(g_uhg_gpu.d_xn);
    if (g_uhg_gpu.d_q) cudaFree(g_uhg_gpu.d_q);
    if (g_uhg_gpu.d_k) cudaFree(g_uhg_gpu.d_k);
    if (g_uhg_gpu.d_v) cudaFree(g_uhg_gpu.d_v);
    if (g_uhg_gpu.d_qkv) cudaFree(g_uhg_gpu.d_qkv);
    if (g_uhg_gpu.d_att_o) cudaFree(g_uhg_gpu.d_att_o);
    if (g_uhg_gpu.d_proj_o) cudaFree(g_uhg_gpu.d_proj_o);
    if (g_uhg_gpu.d_gate) cudaFree(g_uhg_gpu.d_gate);
    if (g_uhg_gpu.d_up) cudaFree(g_uhg_gpu.d_up);
    if (g_uhg_gpu.d_gu) cudaFree(g_uhg_gpu.d_gu);
    if (g_uhg_gpu.d_eout) cudaFree(g_uhg_gpu.d_eout);
    if (g_uhg_gpu.d_sho) cudaFree(g_uhg_gpu.d_sho);
    if (g_uhg_gpu.d_moe_w) cudaFree(g_uhg_gpu.d_moe_w);
    if (g_uhg_gpu.d_logits) cudaFree(g_uhg_gpu.d_logits);
    if (g_uhg_gpu.d_xq) cudaFree(g_uhg_gpu.d_xq);
    if (g_uhg_gpu.d_xsc) cudaFree(g_uhg_gpu.d_xsc);
    memset(&g_uhg_gpu, 0, sizeof(g_uhg_gpu));
}

extern "C" int hg_cuda_uhg_init(const uhg_gpu_model_t *desc) {
    if (!desc || desc->head_dim > 256 || desc->n_experts > 512) return 0;
    pthread_mutex_lock(&g_mu);
    ensure_init_locked();
    if (!g_enabled || g_n_gpus <= 0) {
        pthread_mutex_unlock(&g_mu);
        return 0;
    }
    int dev = g_gpus[0];
    pthread_mutex_unlock(&g_mu);

    hg_cuda_uhg_free();
    cudaSetDevice(dev);
    g_uhg_gpu.dev = dev;
    g_uhg_gpu.max_seq = desc->max_seq;
    g_uhg_gpu.n_layers = desc->n_layers;
    g_uhg_gpu.d_model = desc->d_model;
    g_uhg_gpu.ffn_dim = desc->ffn_dim;
    g_uhg_gpu.vocab_size = desc->vocab_size;
    g_uhg_gpu.n_heads = desc->n_heads;
    g_uhg_gpu.n_kv_heads = desc->n_kv_heads;
    g_uhg_gpu.head_dim = desc->head_dim;
    g_uhg_gpu.rot_dim = desc->rot_dim;
    g_uhg_gpu.rope_style = desc->rope_style;
    g_uhg_gpu.act_kind = desc->act_kind;
    g_uhg_gpu.norm_add_one = desc->norm_add_one;
    g_uhg_gpu.tie_word_embeddings = desc->tie_word_embeddings;
    g_uhg_gpu.n_experts = desc->n_experts;
    g_uhg_gpu.moe_top_k = desc->moe_top_k;
    g_uhg_gpu.moe_ffn_dim = desc->moe_ffn_dim;
    g_uhg_gpu.norm_topk_prob = desc->norm_topk_prob;
    g_uhg_gpu.has_shared_expert = desc->has_shared_expert;
    g_uhg_gpu.shared_ffn_dim = desc->shared_ffn_dim;
    g_uhg_gpu.has_gemma2_4norms = desc->has_gemma2_4norms;
    g_uhg_gpu.rms_eps = desc->rms_eps;
    g_uhg_gpu.embed_scale = desc->embed_scale;
    g_uhg_gpu.routed_scaling_factor = desc->routed_scaling_factor;
    g_uhg_gpu.attn_softcap = desc->attn_softcap;
    g_uhg_gpu.final_softcap = desc->final_softcap;
    g_uhg_gpu.attn_scale = desc->attn_scale;

    uint32_t D = desc->d_model, Hq = desc->n_heads, Hkv = desc->n_kv_heads, hd = desc->head_dim;
    uint32_t q_dim = Hq * hd, kv_dim = Hkv * hd;
    if (!upload_f32_1d(desc->inv_freq, desc->rot_dim / 2u, &g_uhg_gpu.d_inv_freq) ||
        !upload_f32_1d(desc->final_norm, D, &g_uhg_gpu.d_final_norm) ||
        !upload_f32_1d(desc->lm_head_bias, desc->vocab_size, &g_uhg_gpu.d_lm_head_bias) ||
        !upload_dev_mat(&desc->embed_tokens, &g_uhg_gpu.embed_tokens)) {
        hg_cuda_uhg_free();
        return 0;
    }
    if (desc->tie_word_embeddings) {
        g_uhg_gpu.lm_head = g_uhg_gpu.embed_tokens;
    } else if (!upload_dev_mat(&desc->lm_head, &g_uhg_gpu.lm_head)) {
        hg_cuda_uhg_free();
        return 0;
    }

    g_uhg_gpu.layers = (dev_uhg_layer_t *)calloc(desc->n_layers, sizeof(dev_uhg_layer_t));
    if (!g_uhg_gpu.layers) { hg_cuda_uhg_free(); return 0; }

    size_t kv_bytes = (size_t)desc->max_seq * (size_t)kv_dim * sizeof(uint16_t);
    for (uint32_t l = 0; l < desc->n_layers; l++) {
        const uhg_gpu_layer_t *SL = &desc->layers[l];
        dev_uhg_layer_t *DL = &g_uhg_gpu.layers[l];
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
            !upload_dev_mat(&SL->q_proj, &DL->q_proj) ||
            !upload_dev_mat(&SL->k_proj, &DL->k_proj) ||
            !upload_dev_mat(&SL->v_proj, &DL->v_proj) ||
            !upload_dev_mat(&SL->qkv_proj, &DL->qkv_proj) ||
            !upload_dev_mat(&SL->o_proj, &DL->o_proj)) {
            hg_cuda_uhg_free();
            return 0;
        }
        if (desc->n_experts == 0) {
            if (!upload_dev_mat(&SL->gate_proj, &DL->gate_proj) ||
                !upload_dev_mat(&SL->up_proj, &DL->up_proj) ||
                !upload_dev_mat(&SL->gate_up_proj, &DL->gate_up_proj) ||
                !upload_dev_mat(&SL->down_proj, &DL->down_proj)) {
                hg_cuda_uhg_free();
                return 0;
            }
        } else {
            if (!upload_f32_1d(SL->router_w, (size_t)desc->n_experts * D, &DL->d_router_w) ||
                !upload_f32_1d(SL->router_bias, desc->n_experts, &DL->d_router_bias) ||
                !upload_f32_1d(SL->shared_gate_w, D, &DL->d_shared_gate_w)) {
                hg_cuda_uhg_free();
                return 0;
            }
            DL->experts = (dev_uhg_exp_t *)calloc(desc->n_experts, sizeof(dev_uhg_exp_t));
            if (!DL->experts) { hg_cuda_uhg_free(); return 0; }
            for (uint32_t e = 0; e < desc->n_experts; e++) {
                if (!upload_dev_mat(&SL->experts[e].gate, &DL->experts[e].gate) ||
                    !upload_dev_mat(&SL->experts[e].up, &DL->experts[e].up) ||
                    !upload_dev_mat(&SL->experts[e].down, &DL->experts[e].down) ||
                    !upload_dev_mat(&SL->experts[e].gate_up, &DL->experts[e].gate_up)) {
                    hg_cuda_uhg_free();
                    return 0;
                }
            }
            size_t exp_tbl_b = (size_t)desc->n_experts * sizeof(dev_uhg_exp_t);
            if (cudaMalloc(&DL->d_experts, exp_tbl_b) != cudaSuccess) {
                cudaGetLastError();
                hg_cuda_uhg_free();
                return 0;
            }
            cudaMemcpy(DL->d_experts, DL->experts, exp_tbl_b, cudaMemcpyHostToDevice);
            if (desc->has_shared_expert) {
                if (!upload_dev_mat(&SL->shared_exp.gate, &DL->shared_exp.gate) ||
                    !upload_dev_mat(&SL->shared_exp.up, &DL->shared_exp.up) ||
                    !upload_dev_mat(&SL->shared_exp.down, &DL->shared_exp.down) ||
                    !upload_dev_mat(&SL->shared_exp.gate_up, &DL->shared_exp.gate_up)) {
                    hg_cuda_uhg_free();
                    return 0;
                }
            }
        }
        if (cudaMalloc(&DL->d_k_cache, kv_bytes) != cudaSuccess ||
            cudaMalloc(&DL->d_v_cache, kv_bytes) != cudaSuccess) {
            cudaGetLastError();
            hg_cuda_uhg_free();
            return 0;
        }
    }

    size_t max_ffn = desc->ffn_dim;
    if (desc->moe_ffn_dim > max_ffn) max_ffn = desc->moe_ffn_dim;
    if (desc->shared_ffn_dim > max_ffn) max_ffn = desc->shared_ffn_dim;
    if (max_ffn < 256) max_ffn = 256;
    g_uhg_gpu.max_ffn = max_ffn;

    size_t tcap = 128;
    size_t k_lim_max = (desc->n_experts > 0) ? (desc->moe_top_k <= 32 ? desc->moe_top_k : 32) : 1;
    size_t pair_cap = tcap * k_lim_max;
    g_uhg_gpu.tok_cap = tcap;
    size_t qkv_d = q_dim + 2u * kv_dim;
    if (cudaMalloc(&g_uhg_gpu.d_ids,     tcap * sizeof(int)) != cudaSuccess ||
        cudaMalloc(&g_uhg_gpu.d_argmax,  sizeof(int)) != cudaSuccess ||
        cudaMalloc(&g_uhg_gpu.d_moe_ids, pair_cap * sizeof(int)) != cudaSuccess ||
        cudaMalloc(&g_uhg_gpu.d_moe_w,   pair_cap * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&g_uhg_gpu.d_x,       tcap * D * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&g_uhg_gpu.d_xn,      tcap * D * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&g_uhg_gpu.d_q,       tcap * q_dim * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&g_uhg_gpu.d_k,       tcap * kv_dim * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&g_uhg_gpu.d_v,       tcap * kv_dim * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&g_uhg_gpu.d_qkv,     tcap * qkv_d * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&g_uhg_gpu.d_att_o,   tcap * q_dim * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&g_uhg_gpu.d_proj_o,  tcap * D * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&g_uhg_gpu.d_gate,    pair_cap * max_ffn * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&g_uhg_gpu.d_up,      pair_cap * max_ffn * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&g_uhg_gpu.d_gu,      pair_cap * max_ffn * 2u * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&g_uhg_gpu.d_eout,    D * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&g_uhg_gpu.d_sho,     tcap * D * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&g_uhg_gpu.d_logits,  desc->vocab_size * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&g_uhg_gpu.d_xq,      pair_cap * g_uhg_gpu.max_k_pad) != cudaSuccess ||
        cudaMalloc(&g_uhg_gpu.d_xsc,     pair_cap * (g_uhg_gpu.max_k_pad >> 7) * sizeof(float)) != cudaSuccess) {
        cudaGetLastError();
        hg_cuda_uhg_free();
        return 0;
    }

    static const int8_t lut16[16] = {-127,-96,-75,-58,-44,-31,-18,-6,6,18,31,44,58,75,96,127};
    cudaMemcpyToSymbol(c_lut16_acc, lut16, 16);
    g_uhg_gpu.active = 1;
    return 1;
}

static int uhg_gpu_forward_chunk(const int *h_ids, int T, int base_pos, int is_last_chunk, float *h_out_logits, int *h_out_argmax) {
    int dev = g_uhg_gpu.dev;
    pthread_mutex_lock(&g_dev_mu[dev]);
    cudaSetDevice(dev);
    cudaStream_t st = g_st[dev];

    uint32_t D = g_uhg_gpu.d_model, Hq = g_uhg_gpu.n_heads, Hkv = g_uhg_gpu.n_kv_heads, hd = g_uhg_gpu.head_dim;
    uint32_t q_dim = Hq * hd, kv_dim = Hkv * hd;
    size_t ids_b = (size_t)T * sizeof(int);
    size_t logits_b = (size_t)g_uhg_gpu.vocab_size * sizeof(float);
    if (!ensure_pinned_bufs_locked(dev, ids_b < 256 ? 256 : ids_b, logits_b + 64u)) {
        pthread_mutex_unlock(&g_dev_mu[dev]);
        return 0;
    }

    memcpy(g_pin_in[dev], h_ids, ids_b);
    cudaMemcpyAsync(g_uhg_gpu.d_ids, g_pin_in[dev], ids_b, cudaMemcpyHostToDevice, st);

    uint32_t nb_emb = g_uhg_gpu.embed_tokens.k_pad >> 7;
    k_uhg_embed<<<dim3(nb_emb, (unsigned int)T), 128, 0, st>>>(
        g_uhg_gpu.d_ids, T,
        g_uhg_gpu.embed_tokens.d_tiles, g_uhg_gpu.embed_tokens.d_scales, g_uhg_gpu.embed_tokens.d_pre_diag,
        g_uhg_gpu.embed_tokens.r_orig, g_uhg_gpu.embed_tokens.k_pad, g_uhg_gpu.embed_tokens.bits,
        D, g_uhg_gpu.embed_scale, g_uhg_gpu.d_x
    );

    int td_elems = T * (int)D;
    for (uint32_t l = 0; l < g_uhg_gpu.n_layers; l++) {
        dev_uhg_layer_t *L = &g_uhg_gpu.layers[l];
        k_uhg_rmsnorm<<<T, 256, 0, st>>>(g_uhg_gpu.d_x, L->d_in_norm, g_uhg_gpu.d_xn, (int)D, g_uhg_gpu.rms_eps, (int)g_uhg_gpu.norm_add_one);

        if (L->qkv_proj.present) {
            uhg_dev_linear(&L->qkv_proj, g_uhg_gpu.d_xn, NULL, g_uhg_gpu.d_qkv, T, st);
            int tot_qkv = T * (int)(q_dim + 2u * kv_dim);
            k_uhg_split_qkv<<<(tot_qkv + 255) / 256, 256, 0, st>>>(
                g_uhg_gpu.d_qkv, g_uhg_gpu.d_q, g_uhg_gpu.d_k, g_uhg_gpu.d_v, T, (int)q_dim, (int)kv_dim
            );
        } else {
            uhg_dev_linear(&L->q_proj, g_uhg_gpu.d_xn, L->d_q_bias, g_uhg_gpu.d_q, T, st);
            uhg_dev_linear(&L->k_proj, g_uhg_gpu.d_xn, L->d_k_bias, g_uhg_gpu.d_k, T, st);
            uhg_dev_linear(&L->v_proj, g_uhg_gpu.d_xn, L->d_v_bias, g_uhg_gpu.d_v, T, st);
        }

        if (L->d_q_norm && !L->q_norm_per_head) {
            k_uhg_rmsnorm<<<T, 256, 0, st>>>(g_uhg_gpu.d_q, L->d_q_norm, g_uhg_gpu.d_q, (int)q_dim, g_uhg_gpu.rms_eps, (int)g_uhg_gpu.norm_add_one);
        }
        if (L->d_k_norm && !L->q_norm_per_head) {
            k_uhg_rmsnorm<<<T, 256, 0, st>>>(g_uhg_gpu.d_k, L->d_k_norm, g_uhg_gpu.d_k, (int)kv_dim, g_uhg_gpu.rms_eps, (int)g_uhg_gpu.norm_add_one);
        }

        k_uhg_qknorm_rope_kv<<<dim3(Hq + Hkv, (unsigned int)T), 128, 0, st>>>(
            g_uhg_gpu.d_q, g_uhg_gpu.d_k, g_uhg_gpu.d_v,
            L->d_q_norm, L->d_k_norm, L->q_norm_per_head,
            g_uhg_gpu.d_inv_freq, L->d_k_cache, L->d_v_cache,
            base_pos, (int)Hq, (int)Hkv, (int)hd, (int)g_uhg_gpu.rot_dim,
            (int)g_uhg_gpu.rope_style, g_uhg_gpu.rms_eps, (int)g_uhg_gpu.norm_add_one
        );

        k_uhg_gqa_attn<<<dim3(Hq, (unsigned int)T), 128, 0, st>>>(
            g_uhg_gpu.d_q, L->d_k_cache, L->d_v_cache, g_uhg_gpu.d_att_o,
            base_pos, (int)Hq, (int)Hkv, (int)hd, g_uhg_gpu.attn_scale, g_uhg_gpu.attn_softcap
        );

        uhg_dev_linear(&L->o_proj, g_uhg_gpu.d_att_o, L->d_o_bias, g_uhg_gpu.d_proj_o, T, st);
        if (g_uhg_gpu.has_gemma2_4norms && L->d_post_attn_norm) {
            k_uhg_rmsnorm<<<T, 256, 0, st>>>(g_uhg_gpu.d_proj_o, L->d_post_attn_norm, g_uhg_gpu.d_proj_o, (int)D, g_uhg_gpu.rms_eps, (int)g_uhg_gpu.norm_add_one);
        }
        k_uhg_add_scaled<<<(td_elems + 255) / 256, 256, 0, st>>>(g_uhg_gpu.d_x, g_uhg_gpu.d_proj_o, 1.0f, td_elems);

        const float *d_ffn_ln = (g_uhg_gpu.has_gemma2_4norms && L->d_pre_ffn_norm) ? L->d_pre_ffn_norm : L->d_post_attn_norm;
        if (d_ffn_ln) {
            k_uhg_rmsnorm<<<T, 256, 0, st>>>(g_uhg_gpu.d_x, d_ffn_ln, g_uhg_gpu.d_xn, (int)D, g_uhg_gpu.rms_eps, (int)g_uhg_gpu.norm_add_one);
        } else {
            cudaMemcpyAsync(g_uhg_gpu.d_xn, g_uhg_gpu.d_x, (size_t)td_elems * sizeof(float), cudaMemcpyDeviceToDevice, st);
        }

        if (g_uhg_gpu.n_experts == 0) {
            dev_uhg_exp_t dex = {L->gate_proj, L->up_proj, L->down_proj, L->gate_up_proj};
            uhg_dev_mlp(&dex, g_uhg_gpu.d_xn, g_uhg_gpu.d_proj_o, T, g_uhg_gpu.ffn_dim, st);
        } else {
            /* 100% GPU-Resident MoE: Router + Indirect Expert Up/GLU/Down — ZERO CPU syncs! */
            cudaMemsetAsync(g_uhg_gpu.d_proj_o, 0, (size_t)td_elems * sizeof(float), st);
            int k_lim = g_uhg_gpu.moe_top_k <= 32 ? (int)g_uhg_gpu.moe_top_k : 32;
            int n_pairs = T * k_lim;
            uint32_t m_ffn = g_uhg_gpu.moe_ffn_dim;
            uint32_t d_kpad = ((D + 127u) & ~127u);
            uint32_t ffn_kpad = ((m_ffn + 127u) & ~127u);
            uint32_t ffn_rpad = ((m_ffn + 15u) & ~15u);
            uint32_t gu_rpad  = ((m_ffn * 2u + 15u) & ~15u);
            uint32_t d_rpad   = ((D + 15u) & ~15u);

            k_uhg_moe_router<<<T, 256, 0, st>>>(
                g_uhg_gpu.d_xn, L->d_router_w, L->d_router_bias, (int)g_uhg_gpu.n_experts, (int)D,
                k_lim, (int)g_uhg_gpu.norm_topk_prob, g_uhg_gpu.routed_scaling_factor,
                g_uhg_gpu.d_moe_ids, g_uhg_gpu.d_moe_w
            );

            if (L->experts[0].gate_up.present) {
                k_uhg_moe_ind_rot_quant<<<dim3(d_kpad >> 7, (unsigned int)n_pairs), 128, 0, st>>>(
                    g_uhg_gpu.d_xn, 0, L->d_experts, g_uhg_gpu.d_moe_ids, k_lim, 3, (int)D, (int)d_kpad,
                    g_uhg_gpu.d_xq, g_uhg_gpu.d_xsc
                );
                k_uhg_moe_ind_linear<<<dim3(gu_rpad >> 4, (unsigned int)n_pairs), 128, 0, st>>>(
                    L->d_experts, g_uhg_gpu.d_moe_ids, g_uhg_gpu.d_moe_w, k_lim, 3, 0,
                    g_uhg_gpu.d_xq, g_uhg_gpu.d_xsc, g_uhg_gpu.d_gu
                );
                int tot_m = n_pairs * (int)m_ffn;
                k_uhg_fused_glu<<<(tot_m + 255) / 256, 256, 0, st>>>(
                    g_uhg_gpu.d_gu, g_uhg_gpu.d_gate, n_pairs, (int)m_ffn, g_uhg_gpu.act_kind
                );
            } else {
                k_uhg_moe_ind_rot_quant<<<dim3(d_kpad >> 7, (unsigned int)n_pairs), 128, 0, st>>>(
                    g_uhg_gpu.d_xn, 0, L->d_experts, g_uhg_gpu.d_moe_ids, k_lim, 0, (int)D, (int)d_kpad,
                    g_uhg_gpu.d_xq, g_uhg_gpu.d_xsc
                );
                k_uhg_moe_ind_linear<<<dim3(ffn_rpad >> 4, (unsigned int)n_pairs), 128, 0, st>>>(
                    L->d_experts, g_uhg_gpu.d_moe_ids, g_uhg_gpu.d_moe_w, k_lim, 0, 0,
                    g_uhg_gpu.d_xq, g_uhg_gpu.d_xsc, g_uhg_gpu.d_gate
                );
                k_uhg_moe_ind_rot_quant<<<dim3(d_kpad >> 7, (unsigned int)n_pairs), 128, 0, st>>>(
                    g_uhg_gpu.d_xn, 0, L->d_experts, g_uhg_gpu.d_moe_ids, k_lim, 1, (int)D, (int)d_kpad,
                    g_uhg_gpu.d_xq, g_uhg_gpu.d_xsc
                );
                k_uhg_moe_ind_linear<<<dim3(ffn_rpad >> 4, (unsigned int)n_pairs), 128, 0, st>>>(
                    L->d_experts, g_uhg_gpu.d_moe_ids, g_uhg_gpu.d_moe_w, k_lim, 1, 0,
                    g_uhg_gpu.d_xq, g_uhg_gpu.d_xsc, g_uhg_gpu.d_up
                );
                int tot_m = n_pairs * (int)m_ffn;
                k_uhg_glu<<<(tot_m + 255) / 256, 256, 0, st>>>(
                    g_uhg_gpu.d_gate, g_uhg_gpu.d_up, tot_m, g_uhg_gpu.act_kind
                );
            }

            k_uhg_moe_ind_rot_quant<<<dim3(ffn_kpad >> 7, (unsigned int)n_pairs), 128, 0, st>>>(
                g_uhg_gpu.d_gate, 1, L->d_experts, g_uhg_gpu.d_moe_ids, k_lim, 2, (int)m_ffn, (int)ffn_kpad,
                g_uhg_gpu.d_xq, g_uhg_gpu.d_xsc
            );
            k_uhg_moe_ind_linear<<<dim3(d_rpad >> 4, (unsigned int)n_pairs), 128, 0, st>>>(
                L->d_experts, g_uhg_gpu.d_moe_ids, g_uhg_gpu.d_moe_w, k_lim, 2, 1,
                g_uhg_gpu.d_xq, g_uhg_gpu.d_xsc, g_uhg_gpu.d_proj_o
            );

            if (g_uhg_gpu.has_shared_expert) {
                uhg_dev_mlp(&L->shared_exp, g_uhg_gpu.d_xn, g_uhg_gpu.d_sho, T, g_uhg_gpu.shared_ffn_dim, st);
                if (!L->d_shared_gate_w) {
                    k_uhg_add_scaled<<<(td_elems + 255) / 256, 256, 0, st>>>(g_uhg_gpu.d_proj_o, g_uhg_gpu.d_sho, 1.0f, td_elems);
                } else {
                    k_uhg_shared_gate_add<<<T, 256, 0, st>>>(
                        g_uhg_gpu.d_proj_o, g_uhg_gpu.d_sho, g_uhg_gpu.d_xn, L->d_shared_gate_w, T, (int)D
                    );
                }
            }
        }

        if (g_uhg_gpu.has_gemma2_4norms && L->d_post_ffn_norm) {
            k_uhg_rmsnorm<<<T, 256, 0, st>>>(g_uhg_gpu.d_proj_o, L->d_post_ffn_norm, g_uhg_gpu.d_proj_o, (int)D, g_uhg_gpu.rms_eps, (int)g_uhg_gpu.norm_add_one);
        }
        k_uhg_add_scaled<<<(td_elems + 255) / 256, 256, 0, st>>>(g_uhg_gpu.d_x, g_uhg_gpu.d_proj_o, 1.0f, td_elems);
    }

    if (is_last_chunk) {
        k_uhg_rmsnorm<<<1, 256, 0, st>>>(
            g_uhg_gpu.d_x + (size_t)(T - 1) * D, g_uhg_gpu.d_final_norm, g_uhg_gpu.d_xn,
            (int)D, g_uhg_gpu.rms_eps, (int)g_uhg_gpu.norm_add_one
        );
        uhg_dev_linear(&g_uhg_gpu.lm_head, g_uhg_gpu.d_xn, g_uhg_gpu.d_lm_head_bias, g_uhg_gpu.d_logits, 1, st);
        if (g_uhg_gpu.final_softcap > 0.0f) {
            int vs = (int)g_uhg_gpu.vocab_size;
            k_uhg_softcap<<<(vs + 255) / 256, 256, 0, st>>>(g_uhg_gpu.d_logits, vs, g_uhg_gpu.final_softcap);
        }
        if (h_out_argmax) {
            k_argmax_f32<<<1, 256, 0, st>>>(g_uhg_gpu.d_logits, (int)g_uhg_gpu.vocab_size, g_uhg_gpu.d_argmax);
            cudaMemcpyAsync(g_pin_out[dev], g_uhg_gpu.d_argmax, sizeof(int), cudaMemcpyDeviceToHost, st);
        }
        if (h_out_logits) {
            cudaMemcpyAsync(g_pin_out[dev] + 16, g_uhg_gpu.d_logits, logits_b, cudaMemcpyDeviceToHost, st);
        }
    }

    if (cudaStreamSynchronize(st) != cudaSuccess) {
        cudaGetLastError();
        pthread_mutex_unlock(&g_dev_mu[dev]);
        return 0;
    }
    if (is_last_chunk) {
        if (h_out_argmax) memcpy(h_out_argmax, g_pin_out[dev], sizeof(int));
        if (h_out_logits) memcpy(h_out_logits, g_pin_out[dev] + 16, logits_b);
    }
    pthread_mutex_unlock(&g_dev_mu[dev]);
    return 1;
}

extern "C" int hg_cuda_uhg_forward(const int *h_ids, int T, int base_pos, float *h_out_logits, int *h_out_argmax) {
    if (!g_uhg_gpu.active || !h_ids || T <= 0) return 0;
    int chunk = (int)g_uhg_gpu.tok_cap;
    for (int off = 0; off < T; off += chunk) {
        int cur = (off + chunk <= T) ? chunk : (T - off);
        int is_last = (off + cur >= T) ? 1 : 0;
        if (!uhg_gpu_forward_chunk(h_ids + off, cur, base_pos + off, is_last, h_out_logits, h_out_argmax)) {
            return 0;
        }
    }
    return 1;
}




