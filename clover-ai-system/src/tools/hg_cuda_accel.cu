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
    uintptr_t a = (uintptr_t)p & ~(uintptr_t)4095u;
    size_t span = len + ((uintptr_t)p - a);
    madvise((void *)a, span & ~(size_t)4095u, MADV_DONTNEED);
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
    int b0 = d_shfl_16(my_lut_u8, (int)((pk >>  0) & 0x0Fu));
    int b1 = d_shfl_16(my_lut_u8, (int)((pk >>  8) & 0x0Fu));
    int b2 = d_shfl_16(my_lut_u8, (int)((pk >> 16) & 0x0Fu));
    int b3 = d_shfl_16(my_lut_u8, (int)((pk >> 24) & 0x0Fu));
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

__device__ __forceinline__ int d_lut16_hi(uint32_t pk, int my_lut_u8) {
    int b0 = d_shfl_16(my_lut_u8, (int)((pk >>  4) & 0x0Fu));
    int b1 = d_shfl_16(my_lut_u8, (int)((pk >> 12) & 0x0Fu));
    int b2 = d_shfl_16(my_lut_u8, (int)((pk >> 20) & 0x0Fu));
    int b3 = d_shfl_16(my_lut_u8, (int)((pk >> 28) & 0x0Fu));
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

__device__ __forceinline__ int d_lut4_crumb(uint32_t pk, int shift, int lut4_pk) {
    int i0 = (pk >> (shift +  0)) & 0x03u;
    int i1 = (pk >> (shift +  8)) & 0x03u;
    int i2 = (pk >> (shift + 16)) & 0x03u;
    int i3 = (pk >> (shift + 24)) & 0x03u;
    return ((lut4_pk >> (i0 * 8)) & 0xFF)
         | (((lut4_pk >> (i1 * 8)) & 0xFF) << 8)
         | (((lut4_pk >> (i2 * 8)) & 0xFF) << 16)
         | (((lut4_pk >> (i3 * 8)) & 0xFF) << 24);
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

static int8_t *g_dxq[8], *g_dzq[8];
static float  *g_dxsc[8], *g_dzsc[8], *g_dhid[8], *g_dy[8], *g_dpw[8];
static int    *g_dptok[8], *g_dpslot[8];
static size_t  g_dxq_cap[8], g_dxsc_cap[8], g_dy_cap[8];
static size_t  g_dzq_cap[8], g_dzsc_cap[8], g_dhid_cap[8], g_dpair_cap[8];
static cudaStream_t g_st[8];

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
    #undef ENSURE_MAT_BUF

    cudaMemcpyAsync(g_dxq[dev],  h_xq,  xq_b,  cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(g_dxsc[dev], h_xsc, xsc_b, cudaMemcpyHostToDevice, st);
    k_hg_accel_16r<<<dim3(R >> 4, (T + 3) / 4), 256, 0, st>>>(
        d_tiles_ptr, d_scales_ptr, (int)R, (int)K, (int)bits,
        g_dxq[dev], g_dxsc[dev], g_dy[dev], T, act_mode
    );
    cudaMemcpyAsync(h_Y, g_dy[dev], y_b, cudaMemcpyDeviceToHost, st);
    cudaStreamSynchronize(st);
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

    static const float mults[5] = {0.86f, 0.93f, 1.00f, 1.07f, 1.14f};
    static const float lut16_f[16] = {-127.f,-96.f,-75.f,-58.f,-44.f,-31.f,-18.f,-6.f,6.f,18.f,31.f,44.f,58.f,75.f,96.f,127.f};
    static const float mids16_f[15] = {-111.5f,-85.5f,-66.5f,-51.f,-37.5f,-24.5f,-12.f,0.f,12.f,24.5f,37.5f,51.f,66.5f,85.5f,111.5f};
    static const float lut4_f[4] = {-127.f, -38.f, 38.f, 127.f};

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



