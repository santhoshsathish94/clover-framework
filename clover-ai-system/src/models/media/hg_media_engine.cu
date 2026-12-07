/*
 * Clover Native C11 + CUDA Media & Diffusion-Transformer Engine (`libhg_media_engine.so`)
 * (`clover-ai-system/src/models/media/hg_media_engine.cu`)
 *
 * Zero-PyTorch / Zero-Diffusers / Zero-cuDNN native GPU execution for Clover's 5-Sense Media Pipelines,
 * built directly on top of `libhg_cuda_accel.so` (`k_dev_hg_16r_imma64` INT8 Tensor Core `82.4 TOPS` +
 * `k_hg_sage_fa2_imma64` `49.3 TFLOPS` Sage-HG FlashAttention-2 + `k_hg_flash_attn_tc_bf16` + `GroupNorm`):
 *   - `FLUX.2-klein-4B` (`1024x1024` 4-step Rectified-Flow Image Generation: `Qwen3-4B` 27-layer `HG4` encoder +
 *     `5` double / `20` single `HG8` DiT blocks + `AutoencoderKLFlux2` Implicit-GEMM Tensor-Core 2D VAE Decoder)
 *   - Reusable Implicit-GEMM BF16 Tensor-Core `Conv2d` / `Conv1d`, `AdaLN-Zero`, `SwiGLU`, and `Axial RoPE`
 *     primitives shared with `ACE-Step 1.5` and `Wan 2.2 TI2V-5B`!
 */
#include <cuda_runtime.h>
#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#define MEDIA_API extern "C" __attribute__((visibility("default")))

/* Imported Phase 0 Primitives from `libhg_cuda_accel.so` */
extern "C" {
void *hg_cuda_media_upload_mat(
    int dev, const uint8_t *h_tiles, const uint16_t *h_scales, const float *h_pre_diag, const float *h_bias,
    int R_orig, int R_pad, int K_pad, int bits, const uint8_t *h_lut16_u8
);
void hg_cuda_media_free_mat(void *raw_m);
int  hg_cuda_media_gemm_dev_f32(void *raw_m, const float *d_x, float *d_y, int T, int8_t *d_xq, float *d_xsc);
int  hg_cuda_flash_attn_dev_f32(
    int dev, const float *d_Q, const float *d_K, const float *d_V, float *d_O,
    int B, int Tq, int Tk, int Hq, int Hkv, int hd, float scale, int is_causal
);
int  hg_cuda_sage_flash_attn_dev_f32(
    int dev, const float *d_Q, const float *d_K, const float *d_V, float *d_O,
    int B, int Tq, int Tk, int Hq, int Hkv, int hd, float scale, int is_causal
);
int  hg_cuda_adaln_dev_f32(
    int dev, const float *d_x, const float *d_scale, const float *d_shift, float *d_out,
    int B, int T, int D, float eps, int rms_only
);
int  hg_cuda_groupnorm_silu_dev_f32(
    int dev, const float *d_x, const float *d_w, const float *d_b, float *d_y,
    int B, int C, int S, int num_groups, float eps, int apply_silu
);
cudaStream_t hg_cuda_get_device_stream(int dev);
}

__device__ __forceinline__ uint16_t m_f32_to_bf16(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7FFFFFFFu) <= 0x7F800000u) u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}
__device__ __forceinline__ float m_bf16_to_f32(uint16_t b) {
    return __uint_as_float(((uint32_t)b) << 16);
}
__device__ __forceinline__ uint32_t m_pack_bf16x2(float a, float b) {
    return (uint32_t)m_f32_to_bf16(a) | ((uint32_t)m_f32_to_bf16(b) << 16);
}

/* ============================================================================================================
 * 1. Shared CUDA Kernels: RMSNorm, SwiGLU, Axial RoPE, Dense BF16 TC GEMM & Implicit-GEMM Tensor-Core Conv2d
 * ============================================================================================================ */

__global__ void k_m_rmsnorm_affine(const float * __restrict__ x, const float * __restrict__ w, float * __restrict__ y, int rows, int D, float eps) {
    int r = blockIdx.x, tid = threadIdx.x;
    if (r >= rows) return;
    const float *xr = x + (size_t)r * D;
    float *yr       = y + (size_t)r * D;
    float ss = 0.0f;
    for (int d = tid; d < D; d += 256) { float v = xr[d]; ss += v * v; }
    int lane = tid & 31, wid = tid >> 5;
    for (int m = 16; m > 0; m >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, m);
    __shared__ float s_w[8];
    if (lane == 0) s_w[wid] = ss;
    __syncthreads();
    float tot = s_w[0] + s_w[1] + s_w[2] + s_w[3] + s_w[4] + s_w[5] + s_w[6] + s_w[7];
    float inv = rsqrtf(tot / (float)D + eps);
    for (int d = tid; d < D; d += 256) yr[d] = xr[d] * inv * (w ? w[d] : 1.0f);
}

__global__ void k_m_qwen3_qk_norm_rope(
    float * __restrict__ Q, float * __restrict__ K,
    const float * __restrict__ qn, const float * __restrict__ kn,
    int T, int Hq, int Hkv, int hd, float theta, float eps
) {
    int h_all = blockIdx.x, t = blockIdx.y, tid = threadIdx.x; /* 128 threads */
    if (t >= T || tid >= hd) return;
    int is_k = (h_all >= Hq);
    int h    = is_k ? (h_all - Hq) : h_all;
    float *vh = is_k ? (K + ((size_t)t * Hkv + h) * hd) : (Q + ((size_t)t * Hq + h) * hd);
    const float *nw = is_k ? kn : qn;

    float v = vh[tid];
    float ss = v * v;
    int lane = tid & 31, wid = tid >> 5;
    for (int m = 16; m > 0; m >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, m);
    __shared__ float s_w[4];
    if (lane == 0) s_w[wid] = ss;
    __syncthreads();
    float inv = rsqrtf((s_w[0] + s_w[1] + s_w[2] + s_w[3]) / (float)hd + eps);
    vh[tid] = v * inv * nw[tid];
    __syncthreads();

    int half = hd >> 1;
    if (tid < half) {
        float freq = 1.0f / powf(theta, (float)(2 * tid) / (float)hd);
        float ang  = (float)t * freq;
        float cs = cosf(ang), sn = sinf(ang);
        float f1 = vh[tid], f2 = vh[tid + half];
        vh[tid]        = f1 * cs - f2 * sn;
        vh[tid + half] = f2 * cs + f1 * sn;
    }
}

__global__ void k_m_flux2_qk_norm_rope(
    float * __restrict__ Q, float * __restrict__ K,
    const float * __restrict__ qn, const float * __restrict__ kn,
    const float * __restrict__ cos_tab, const float * __restrict__ sin_tab, /* [S, hd] */
    int S, int H, int hd, float eps
) {
    int h_all = blockIdx.x, s = blockIdx.y, tid = threadIdx.x; /* 128 threads */
    if (s >= S || tid >= hd) return;
    int is_k = (h_all >= H);
    int h    = is_k ? (h_all - H) : h_all;
    float *vh = is_k ? (K + ((size_t)s * H + h) * hd) : (Q + ((size_t)s * H + h) * hd);
    const float *nw = is_k ? kn : qn;

    float v = vh[tid];
    float ss = v * v;
    int lane = tid & 31, wid = tid >> 5;
    for (int m = 16; m > 0; m >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, m);
    __shared__ float s_w[4];
    if (lane == 0) s_w[wid] = ss;
    __syncthreads();
    float inv = rsqrtf((s_w[0] + s_w[1] + s_w[2] + s_w[3]) / (float)hd + eps);
    vh[tid] = v * inv * nw[tid];
    __syncthreads();

    /* `use_real_unbind_dim = -1`: consecutive `(2j, 2j+1)` pairs! */
    if ((tid & 1) == 0) {
        float cs = cos_tab[(size_t)s * hd + tid];
        float sn = sin_tab[(size_t)s * hd + tid];
        float re = vh[tid], im = vh[tid + 1];
        vh[tid]     = re * cs - im * sn;
        vh[tid + 1] = im * cs + re * sn;
    }
}

__global__ void k_m_swiglu_pair(const float * __restrict__ g, const float * __restrict__ u, float * __restrict__ y, int n) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= n) return;
    float gv = g[i];
    y[i] = (gv / (1.0f + expf(-gv))) * u[i];
}

__global__ void k_m_flux2_swiglu_split(const float * __restrict__ x, float * __restrict__ y, int rows, int half_d) {
    int idx = blockIdx.x * 256 + threadIdx.x;
    if (idx >= rows * half_d) return;
    int r = idx / half_d, c = idx % half_d;
    const float *xr = x + (size_t)r * (2 * half_d);
    float gv = xr[c];
    y[idx] = (gv / (1.0f + expf(-gv))) * xr[half_d + c];
}

__global__ void k_m_single_split_qkv_mlp(
    const float * __restrict__ proj, /* [S, 27648] */
    float * __restrict__ Q,          /* [S, 3072] */
    float * __restrict__ K,          /* [S, 3072] */
    float * __restrict__ V,          /* [S, 3072] */
    float * __restrict__ mlp_act,    /* [S, 9216] */
    int S
) {
    int idx = blockIdx.x * 256 + threadIdx.x;
    if (idx >= S * 9216) return;
    int s = idx / 9216, c = idx % 9216;
    const float *pr = proj + (size_t)s * 27648;
    if (c < 3072) {
        Q[(size_t)s * 3072 + c] = pr[c];
        K[(size_t)s * 3072 + c] = pr[3072 + c];
        V[(size_t)s * 3072 + c] = pr[6144 + c];
    }
    float gv = pr[9216 + c];
    float uv = pr[18432 + c];
    mlp_act[idx] = (gv / (1.0f + expf(-gv))) * uv;
}

__global__ void k_m_concat_cols(
    const float * __restrict__ a, int da,
    const float * __restrict__ b, int db,
    float * __restrict__ out, int S
) {
    int dtot = da + db;
    int idx = blockIdx.x * 256 + threadIdx.x;
    if (idx >= S * dtot) return;
    int s = idx / dtot, c = idx % dtot;
    out[idx] = (c < da) ? a[(size_t)s * da + c] : b[(size_t)s * db + (c - da)];
}

__global__ void k_m_gated_res_add(float * __restrict__ x, const float * __restrict__ y, const float * __restrict__ gate, int S, int D) {
    int idx = blockIdx.x * 256 + threadIdx.x;
    if (idx >= S * D) return;
    int d = idx % D;
    x[idx] += gate[d] * y[idx];
}

__global__ void k_m_add_inplace(float * __restrict__ x, const float * __restrict__ y, int n) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n) x[i] += y[i];
}

__global__ void k_m_silu_copy(const float * __restrict__ x, float * __restrict__ y, int n) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n) { float v = x[i]; y[i] = v / (1.0f + expf(-v)); }
}

/* Dense BF16 Weight Linear (`Y [T, R] = X [T, K] @ W^T [R, K] + bias`) for lossless T=1 AdaLN & patch embed/out */
__global__ void k_m_dense_bf16_gemv_gemm(
    const uint16_t * __restrict__ W_bf16, const float * __restrict__ bias,
    const float * __restrict__ X, float * __restrict__ Y, int T, int R, int K
) {
    int r = blockIdx.x, t = blockIdx.y, tid = threadIdx.x;
    if (r >= R || t >= T) return;
    const uint16_t *wr = W_bf16 + (size_t)r * K;
    const float *xt    = X + (size_t)t * K;
    float acc = 0.0f;
    for (int k = tid; k < K; k += 256) acc += xt[k] * m_bf16_to_f32(__ldg(&wr[k]));
    int lane = tid & 31, wid = tid >> 5;
    for (int m = 16; m > 0; m >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, m);
    __shared__ float s_w[8];
    if (lane == 0) s_w[wid] = acc;
    __syncthreads();
    if (tid == 0) {
        float sum = s_w[0] + s_w[1] + s_w[2] + s_w[3] + s_w[4] + s_w[5] + s_w[6] + s_w[7];
        if (bias) sum += bias[r];
        Y[(size_t)t * R + r] = sum;
    }
}

/* Dense BF16 Tensor-Core GEMM (`Y [T, R] = X [T, K] @ W^T [R, K] + bias`, `mma.m16n8k16`, `BM=32, BN=32, BK=16`) */
__global__ __launch_bounds__(128, 3) void k_m_dense_tc_bf16(
    const uint16_t * __restrict__ W_bf16, const float * __restrict__ bias,
    const float    * __restrict__ X,      float       * __restrict__ Y,
    int T, int R, int K
) {
#if __CUDA_ARCH__ >= 800
    int r_base = blockIdx.x * 32;
    int t_base = blockIdx.y * 32;
    if (r_base >= R || t_base >= T) return;

    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int gid = lane >> 2, tid4 = lane & 3;
    int w_m = wid >> 1, w_n = wid & 1;

    __shared__ uint32_t sm_W[32][10];
    __shared__ uint32_t sm_X[32][10];
    float acc[2][4] = {{0.0f}};

    for (int k0 = 0; k0 < K; k0 += 16) {
        #pragma unroll
        for (int ld = 0; ld < 2; ld++) {
            int idx = tid + ld * 128;
            int r = idx >> 3, c2 = idx & 7;
            int gr = r_base + r, gk0 = k0 + 2 * c2;
            uint16_t w0 = (gr < R && gk0     < K) ? __ldg(&W_bf16[(size_t)gr * K + gk0])     : 0u;
            uint16_t w1 = (gr < R && gk0 + 1 < K) ? __ldg(&W_bf16[(size_t)gr * K + gk0 + 1]) : 0u;
            sm_W[r][c2] = (uint32_t)w0 | ((uint32_t)w1 << 16);

            int gt = t_base + r;
            float x0 = (gt < T && gk0     < K) ? __ldg(&X[(size_t)gt * K + gk0])     : 0.0f;
            float x1 = (gt < T && gk0 + 1 < K) ? __ldg(&X[(size_t)gt * K + gk0 + 1]) : 0.0f;
            sm_X[r][c2] = m_pack_bf16x2(x0, x1);
        }
        __syncthreads();

        int wr0 = w_m * 16 + gid, wr1 = wr0 + 8;
        uint32_t a0 = sm_W[wr0][tid4], a1 = sm_W[wr1][tid4], a2 = sm_W[wr0][4 + tid4], a3 = sm_W[wr1][4 + tid4];
        #pragma unroll
        for (int nt = 0; nt < 2; nt++) {
            int tr = w_n * 16 + nt * 8 + gid;
            uint32_t b0 = sm_X[tr][tid4], b1 = sm_X[tr][4 + tid4];
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                : "=f"(acc[nt][0]), "=f"(acc[nt][1]), "=f"(acc[nt][2]), "=f"(acc[nt][3])
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
                  "f"(acc[nt][0]), "f"(acc[nt][1]), "f"(acc[nt][2]), "f"(acc[nt][3])
            );
        }
        __syncthreads();
    }

    int oc0 = r_base + w_m * 16 + gid, oc1 = oc0 + 8;
    float b0 = (bias && oc0 < R) ? bias[oc0] : 0.0f;
    float b1 = (bias && oc1 < R) ? bias[oc1] : 0.0f;
    #pragma unroll
    for (int nt = 0; nt < 2; nt++) {
        int gt0 = t_base + w_n * 16 + nt * 8 + 2 * tid4, gt1 = gt0 + 1;
        if (gt0 < T) {
            if (oc0 < R) Y[(size_t)gt0 * R + oc0] = acc[nt][0] + b0;
            if (oc1 < R) Y[(size_t)gt0 * R + oc1] = acc[nt][2] + b1;
        }
        if (gt1 < T) {
            if (oc0 < R) Y[(size_t)gt1 * R + oc0] = acc[nt][1] + b0;
            if (oc1 < R) Y[(size_t)gt1 * R + oc1] = acc[nt][3] + b1;
        }
    }
#endif
}

/* Implicit-GEMM BF16 Tensor-Core `Conv2d` (`BM=64` out-ch x `BN=64` coalesced spatial pixels x `BK=16` `mma.m16n8k16`, ZERO im2col!) */
__global__ __launch_bounds__(128, 2) void k_m_conv2d_implicit_tc_bf16(
    const float    * __restrict__ X,      /* [C_in, H, W] */
    const uint16_t * __restrict__ W_bf16, /* [C_out, K_tot] */
    const float    * __restrict__ bias,   /* [C_out] */
    float          * __restrict__ Y,      /* [C_out, H, W] */
    int C_in, int C_out, int H, int W, int kH, int kW, int pad
) {
#if __CUDA_ARCH__ >= 800
    int co_base = blockIdx.x * 64;
    int sp_base = blockIdx.y * 64;
    int HW      = H * W;
    if (co_base >= C_out || sp_base >= HW) return;

    int tid  = threadIdx.x; /* 0..127 */
    int wid  = tid >> 5;    /* 0..3 */
    int lane = tid & 31;
    int gid  = lane >> 2;   /* 0..7 */
    int tid4 = lane & 3;    /* 0..3 */
    int w_m  = wid >> 1;    /* 0..1 -> 32 out-channels (`2 x m16`) */
    int w_n  = wid & 1;     /* 0..1 -> 32 pixels (`4 x n8`) */

    int K_tot = C_in * kH * kW;
    int kk    = kH * kW;

    /* Precompute pixel `(py, px)` once per thread (`p = tid & 63` -> 64 adjacent coalesced NCHW pixels!) */
    int p64   = tid & 63;
    int k_grp = tid >> 6;   /* 0..1 */
    int gp64  = sp_base + p64;
    int py64  = gp64 / W, px64 = gp64 % W;

    __shared__ uint32_t sm_W[64][10]; /* 64 out-ch x 16 bf16s (8 u32) */
    __shared__ uint32_t sm_X[64][10]; /* 64 pixels x 16 bf16s (8 u32) */

    float acc[2][4][4] = {{{0.0f}}};

    for (int k0 = 0; k0 < K_tot; k0 += 16) {
        /* Coalesced load W `[64, 16]` bf16 -> `512` u32s (`4` per thread) */
        #pragma unroll
        for (int ld = 0; ld < 4; ld++) {
            int idx = tid + ld * 128; /* 0..511 */
            int r   = idx >> 3;       /* 0..63 */
            int c2  = idx & 7;        /* 0..7 */
            int gc  = co_base + r;
            int gk0 = k0 + 2 * c2;
            uint16_t w0 = (gc < C_out && gk0     < K_tot) ? __ldg(&W_bf16[(size_t)gc * K_tot + gk0])     : 0u;
            uint16_t w1 = (gc < C_out && gk0 + 1 < K_tot) ? __ldg(&W_bf16[(size_t)gc * K_tot + gk0 + 1]) : 0u;
            sm_W[r][c2] = (uint32_t)w0 | ((uint32_t)w1 << 16);
        }

        /* Coalesced NCHW load X `[64 adjacent pixels, 16 K-positions]`: `p64 = tid & 63` reads contiguous `(py64, px64)`! */
        #pragma unroll
        for (int step = 0; step < 4; step++) {
            int c2 = step * 2 + k_grp; /* 0..7 */
            float v0 = 0.0f, v1 = 0.0f;
            if (gp64 < HW) {
                int gk0 = k0 + 2 * c2;
                if (gk0 < K_tot) {
                    int ci = gk0 / kk, rem = gk0 % kk;
                    int iy = py64 + (rem / kW) - pad, ix = px64 + (rem % kW) - pad;
                    if (iy >= 0 && iy < H && ix >= 0 && ix < W) v0 = __ldg(&X[((size_t)ci * H + iy) * W + ix]);
                }
                int gk1 = gk0 + 1;
                if (gk1 < K_tot) {
                    int ci = gk1 / kk, rem = gk1 % kk;
                    int iy = py64 + (rem / kW) - pad, ix = px64 + (rem % kW) - pad;
                    if (iy >= 0 && iy < H && ix >= 0 && ix < W) v1 = __ldg(&X[((size_t)ci * H + iy) * W + ix]);
                }
            }
            sm_X[p64][c2] = m_pack_bf16x2(v0, v1);
        }
        __syncthreads();

        #pragma unroll
        for (int mt = 0; mt < 2; mt++) {
            int wr0 = w_m * 32 + mt * 16 + gid;
            int wr1 = wr0 + 8;
            uint32_t a0 = sm_W[wr0][tid4],     a1 = sm_W[wr1][tid4];
            uint32_t a2 = sm_W[wr0][4 + tid4], a3 = sm_W[wr1][4 + tid4];
            #pragma unroll
            for (int nt = 0; nt < 4; nt++) {
                int pr = w_n * 32 + nt * 8 + gid;
                uint32_t b0 = sm_X[pr][tid4], b1 = sm_X[pr][4 + tid4];
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(acc[mt][nt][0]), "=f"(acc[mt][nt][1]), "=f"(acc[mt][nt][2]), "=f"(acc[mt][nt][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
                      "f"(acc[mt][nt][0]), "f"(acc[mt][nt][1]), "f"(acc[mt][nt][2]), "f"(acc[mt][nt][3])
                );
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int mt = 0; mt < 2; mt++) {
        int out_c0 = co_base + w_m * 32 + mt * 16 + gid;
        int out_c1 = out_c0 + 8;
        float b0 = (bias && out_c0 < C_out) ? bias[out_c0] : 0.0f;
        float b1 = (bias && out_c1 < C_out) ? bias[out_c1] : 0.0f;
        #pragma unroll
        for (int nt = 0; nt < 4; nt++) {
            int gp0 = sp_base + w_n * 32 + nt * 8 + 2 * tid4;
            int gp1 = gp0 + 1;
            if (out_c0 < C_out) {
                if (gp0 < HW) Y[(size_t)out_c0 * HW + gp0] = acc[mt][nt][0] + b0;
                if (gp1 < HW) Y[(size_t)out_c0 * HW + gp1] = acc[mt][nt][1] + b0;
            }
            if (out_c1 < C_out) {
                if (gp0 < HW) Y[(size_t)out_c1 * HW + gp0] = acc[mt][nt][2] + b1;
                if (gp1 < HW) Y[(size_t)out_c1 * HW + gp1] = acc[mt][nt][3] + b1;
            }
        }
    }
#endif
}

__global__ void k_m_upsample2x_nchw(const float * __restrict__ x, float * __restrict__ y, int C, int H, int W) {
    int H2 = H * 2, W2 = W * 2;
    int total = C * H2 * W2;
    int idx = blockIdx.x * 256 + threadIdx.x;
    if (idx >= total) return;
    int c  = idx / (H2 * W2);
    int rem = idx % (H2 * W2);
    int oy = rem / W2, ox = rem % W2;
    y[idx] = x[((size_t)c * H + (oy >> 1)) * W + (ox >> 1)];
}

__global__ void k_m_nchw_to_nhwc(const float * __restrict__ x, float * __restrict__ y, int C, int HW) {
    int idx = blockIdx.x * 256 + threadIdx.x;
    if (idx >= C * HW) return;
    int p = idx / C, c = idx % C;
    y[idx] = x[(size_t)c * HW + p];
}

__global__ void k_m_nhwc_to_nchw(const float * __restrict__ x, float * __restrict__ y, int C, int HW) {
    int idx = blockIdx.x * 256 + threadIdx.x;
    if (idx >= C * HW) return;
    int c = idx / HW, p = idx % HW;
    y[idx] = x[(size_t)p * C + c];
}

__global__ void k_m_f32_to_bf16_arr(const float * __restrict__ x, uint16_t * __restrict__ y, int n) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n) y[i] = m_f32_to_bf16(x[i]);
}

__global__ void k_m_transpose_f32_to_bf16(const float * __restrict__ x, uint16_t * __restrict__ y_t, int rows, int cols) {
    int idx = blockIdx.x * 256 + threadIdx.x;
    if (idx >= rows * cols) return;
    int r = idx / cols, c = idx % cols;
    y_t[(size_t)c * rows + r] = m_f32_to_bf16(x[idx]);
}

__global__ void k_m_row_softmax_scale(float * __restrict__ S_mat, int rows, int cols, float scale) {
    int r = blockIdx.x, tid = threadIdx.x;
    if (r >= rows) return;
    float *row = S_mat + (size_t)r * cols;
    float mx = -1e30f;
    for (int c = tid; c < cols; c += 256) mx = fmaxf(mx, row[c] * scale);
    int lane = tid & 31, wid = tid >> 5;
    for (int m = 16; m > 0; m >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, m));
    __shared__ float s_w[8];
    if (lane == 0) s_w[wid] = mx;
    __syncthreads();
    float gmax = s_w[0];
    for (int w = 1; w < 8; w++) gmax = fmaxf(gmax, s_w[w]);

    float sm = 0.0f;
    for (int c = tid; c < cols; c += 256) {
        float ev = expf(row[c] * scale - gmax);
        row[c] = ev;
        sm += ev;
    }
    for (int m = 16; m > 0; m >>= 1) sm += __shfl_xor_sync(0xffffffffu, sm, m);
    if (lane == 0) s_w[wid] = sm;
    __syncthreads();
    float gsum = 1.0f / (s_w[0] + s_w[1] + s_w[2] + s_w[3] + s_w[4] + s_w[5] + s_w[6] + s_w[7] + 1e-12f);
    for (int c = tid; c < cols; c += 256) row[c] *= gsum;
}

__global__ void k_m_vae_to_rgb_u8(const float * __restrict__ nchw, uint8_t * __restrict__ rgb, int HW) {
    int p = blockIdx.x * 256 + threadIdx.x;
    if (p >= HW) return;
    #pragma unroll
    for (int c = 0; c < 3; c++) {
        float v = nchw[(size_t)c * HW + p] * 0.5f + 0.5f;
        v = fminf(1.0f, fmaxf(0.0f, v));
        rgb[p * 3 + c] = (uint8_t)rintf(v * 255.0f);
    }
}

/* ============================================================================================================
 * 2. Complete Zero-PyTorch `FLUX.2-klein-4B` Engine Structs & Forward Pipeline
 * ============================================================================================================ */

typedef struct {
    float *d_in_ln, *d_post_ln, *d_qn, *d_kn;
    void  *q, *k, *v, *o, *gate, *up, *down;
} f2_te_layer_t;

typedef struct {
    float *d_nq, *d_nk, *d_naq, *d_nak;
    void  *to_q, *to_k, *to_v, *to_out;
    void  *add_q, *add_k, *add_v, *to_add_out;
    void  *ff_in, *ff_out, *ffc_in, *ffc_out;
} f2_double_blk_t;

typedef struct {
    float *d_nq, *d_nk;
    void  *to_qkv_mlp, *to_out;
} f2_single_blk_t;

typedef struct {
    uint16_t *d_w;
    float    *d_b;
    int       co, ci, kh, kw;
} f2_conv_t;

typedef struct {
    float    *d_n1_w, *d_n1_b, *d_n2_w, *d_n2_b;
    f2_conv_t c1, c2, sc;
    int       has_sc;
} f2_resnet_t;

typedef struct {
    int             dev, ready;
    uint8_t         lut16_u8[16];
    /* Qwen3-4B 27-layer Text Encoder (`HG4/HG8`) */
    void           *te_emb;
    const uint8_t  *h_te_emb_blob;
    void           *te_mmap_ptr;
    size_t          te_mmap_sz;
    f2_te_layer_t   te_layers[27];

    /* Flux2 DiT (`HG8` + lossless `BF16` modulations) */
    uint16_t       *d_x_emb, *d_t_lin1, *d_t_lin2;
    uint16_t       *d_mod_d_img, *d_mod_d_txt, *d_mod_s, *d_norm_out_w, *d_proj_out_w;
    void           *ctx_emb;
    f2_double_blk_t dbl[5];
    f2_single_blk_t sgl[20];

    /* AutoencoderKLFlux2 Decoder */
    float          *d_bn_mean, *d_bn_var;
    f2_conv_t       post_quant_conv, dec_conv_in, dec_conv_out;
    float          *d_conv_norm_out_w, *d_conv_norm_out_b;
    f2_resnet_t     mid_res[2];
    float          *d_mid_gn_w, *d_mid_gn_b, *d_mid_qb, *d_mid_kb, *d_mid_vb, *d_mid_ob;
    uint16_t       *d_mid_qw, *d_mid_kw, *d_mid_vw, *d_mid_ow;
    f2_resnet_t     up_res[4][3];
    f2_conv_t       up_conv[3];

    /* Reusable GPU Scratch Arena + Optional Thalamic Spoke-5 L39 Conditioning Bias */
    int8_t         *d_xq;
    float          *d_xsc;
    float           h_l39_bias_7680[7680];
    float           l39_bias_scale;
    int             has_l39_bias;
} hg_flux2_ctx_t;

static hg_flux2_ctx_t g_f2;

static size_t upload_hg_blob(int dev, const uint8_t *p, const uint8_t *lut16_u8, void **out_m) {
    uint32_t R, raw_k;
    memcpy(&R, p, 4);
    memcpy(&raw_k, p + 4, 4);
    int bits = ((raw_k >> 28) == 8) ? 8 : 4;
    int K    = (int)(raw_k & 0x0FFFFFFFu);
    size_t nb = (size_t)(K >> 7);
    size_t bstride = (bits == 8) ? 2048u : 1024u;
    const float    *pd = (const float *)(p + 8);
    const uint16_t *sc = (const uint16_t *)(p + 8 + (size_t)K * 4);
    const uint8_t  *tl = p + 8 + (size_t)K * 4 + (size_t)R * nb * 2;
    *out_m = hg_cuda_media_upload_mat(dev, tl, sc, pd, NULL, (int)R, (int)R, K, bits, lut16_u8);
    return 8u + (size_t)K * 4u + (size_t)R * nb * 2u + (size_t)(R >> 4) * nb * bstride;
}

static void *upload_dev_bytes(const void *src, size_t nb) {
    void *d = NULL;
    if (cudaMalloc(&d, nb) != cudaSuccess) return NULL;
    cudaMemcpy(d, src, nb, cudaMemcpyHostToDevice);
    return d;
}

static uint8_t *read_file_all(const char *path, size_t *out_sz) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    uint8_t *buf = (uint8_t *)malloc((size_t)sz);
    if (!buf || fread(buf, 1, (size_t)sz, f) != (size_t)sz) { fclose(f); free(buf); return NULL; }
    fclose(f);
    *out_sz = (size_t)sz;
    return buf;
}

/* Simple JSON substring lookup for `vae_decoder.bin` header */
static const uint8_t *find_vae_tensor(const char *hdr_json, const uint8_t *body, const char *name, size_t *out_nb) {
    char pat[256];
    snprintf(pat, sizeof(pat), "\"name\": \"%s\"", name);
    const char *hit = strstr(hdr_json, pat);
    if (!hit) return NULL;
    const char *op = strstr(hit, "\"offset\":");
    const char *np = strstr(hit, "\"nbytes\":");
    if (!op || !np) return NULL;
    unsigned long long off = strtoull(op + 9, NULL, 10);
    unsigned long long nb  = strtoull(np + 9, NULL, 10);
    if (out_nb) *out_nb = (size_t)nb;
    return body + off;
}

static void load_f2_conv(const char *hj, const uint8_t *body, const char *pfx, int co, int ci, int kh, int kw, f2_conv_t *c) {
    char wn[256], bn[256];
    snprintf(wn, sizeof(wn), "%s.weight", pfx);
    snprintf(bn, sizeof(bn), "%s.bias", pfx);
    size_t wnb = 0, bnb = 0;
    const uint8_t *wp = find_vae_tensor(hj, body, wn, &wnb);
    const uint8_t *bp = find_vae_tensor(hj, body, bn, &bnb);
    c->co = co; c->ci = ci; c->kh = kh; c->kw = kw;
    c->d_w = (uint16_t *)upload_dev_bytes(wp, wnb);
    c->d_b = (float *)upload_dev_bytes(bp, bnb);
}

static void *upload_vae_tensor(const char *hj, const uint8_t *body, const char *name) {
    size_t nb = 0;
    const uint8_t *p = find_vae_tensor(hj, body, name, &nb);
    if (!p || nb == 0) return NULL;
    return upload_dev_bytes(p, nb);
}

static void load_f2_resnet(const char *hj, const uint8_t *body, const char *pfx, int ci, int co, f2_resnet_t *r) {
    char k[256];
    snprintf(k, sizeof(k), "%s.norm1.weight", pfx); r->d_n1_w = (float *)upload_vae_tensor(hj, body, k);
    snprintf(k, sizeof(k), "%s.norm1.bias",   pfx); r->d_n1_b = (float *)upload_vae_tensor(hj, body, k);
    snprintf(k, sizeof(k), "%s.norm2.weight", pfx); r->d_n2_w = (float *)upload_vae_tensor(hj, body, k);
    snprintf(k, sizeof(k), "%s.norm2.bias",   pfx); r->d_n2_b = (float *)upload_vae_tensor(hj, body, k);
    snprintf(k, sizeof(k), "%s.conv1", pfx); load_f2_conv(hj, body, k, co, ci, 3, 3, &r->c1);
    snprintf(k, sizeof(k), "%s.conv2", pfx); load_f2_conv(hj, body, k, co, co, 3, 3, &r->c2);
    r->has_sc = (ci != co) ? 1 : 0;
    if (r->has_sc) {
        snprintf(k, sizeof(k), "%s.conv_shortcut", pfx);
        load_f2_conv(hj, body, k, co, ci, 1, 1, &r->sc);
    }
}

MEDIA_API int hg_flux2_init(const char *model_dir, int dev) {
    if (g_f2.ready && g_f2.dev == dev) return 0;
    memset(&g_f2, 0, sizeof(g_f2));
    g_f2.dev = dev;
    cudaSetDevice(dev);

    char path[1024];
    /* 1. Load `text_encoder.hg4` (mmap so embedding lookup stays fast on host/device) */
    snprintf(path, sizeof(path), "%s/text_encoder.hg4", model_dir);
    int fd = open(path, O_RDONLY);
    if (fd < 0) return -1;
    struct stat st_b;
    fstat(fd, &st_b);
    g_f2.te_mmap_sz  = (size_t)st_b.st_size;
    g_f2.te_mmap_ptr = mmap(NULL, g_f2.te_mmap_sz, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (g_f2.te_mmap_ptr == MAP_FAILED) return -2;

    const uint8_t *tp = (const uint8_t *)g_f2.te_mmap_ptr;
    if (memcmp(tp, "F2TE", 4) != 0) return -3;
    uint32_t te_hdr[4];
    memcpy(te_hdr, tp + 4, 16);
    uint32_t emb_len = te_hdr[3];
    memcpy(g_f2.lut16_u8, tp + 20, 16);
    g_f2.h_te_emb_blob = tp + 36;
    size_t toff = 36 + emb_len;

    for (int l = 0; l < 27; l++) {
        f2_te_layer_t *L = &g_f2.te_layers[l];
        L->d_in_ln   = (float *)upload_dev_bytes(tp + toff, 2560 * 4); toff += 2560 * 4;
        L->d_post_ln = (float *)upload_dev_bytes(tp + toff, 2560 * 4); toff += 2560 * 4;
        L->d_qn      = (float *)upload_dev_bytes(tp + toff, 128 * 4);  toff += 128 * 4;
        L->d_kn      = (float *)upload_dev_bytes(tp + toff, 128 * 4);  toff += 128 * 4;
        uint32_t lens[7];
        memcpy(lens, tp + toff, 28); toff += 28;
        upload_hg_blob(dev, tp + toff, g_f2.lut16_u8, &L->q);    toff += lens[0];
        upload_hg_blob(dev, tp + toff, g_f2.lut16_u8, &L->k);    toff += lens[1];
        upload_hg_blob(dev, tp + toff, g_f2.lut16_u8, &L->v);    toff += lens[2];
        upload_hg_blob(dev, tp + toff, g_f2.lut16_u8, &L->o);    toff += lens[3];
        upload_hg_blob(dev, tp + toff, g_f2.lut16_u8, &L->gate); toff += lens[4];
        upload_hg_blob(dev, tp + toff, g_f2.lut16_u8, &L->up);   toff += lens[5];
        upload_hg_blob(dev, tp + toff, g_f2.lut16_u8, &L->down); toff += lens[6];
    }

    /* 2. Load `dit.hg8` */
    size_t d_sz = 0;
    snprintf(path, sizeof(path), "%s/dit.hg8", model_dir);
    uint8_t *dp = read_file_all(path, &d_sz);
    if (!dp || memcmp(dp, "F2DT", 4) != 0) { free(dp); return -4; }
    uint32_t d_hdr[4];
    memcpy(d_hdr, dp + 4, 16);
    uint32_t ctx_len = d_hdr[3];
    size_t doff = 36;
    g_f2.d_x_emb      = (uint16_t *)upload_dev_bytes(dp + doff, 3072 * 128 * 2);   doff += 3072 * 128 * 2;
    g_f2.d_t_lin1     = (uint16_t *)upload_dev_bytes(dp + doff, 3072 * 256 * 2);   doff += 3072 * 256 * 2;
    g_f2.d_t_lin2     = (uint16_t *)upload_dev_bytes(dp + doff, 3072 * 3072 * 2);  doff += 3072 * 3072 * 2;
    g_f2.d_mod_d_img  = (uint16_t *)upload_dev_bytes(dp + doff, 18432 * 3072 * 2); doff += 18432 * 3072 * 2;
    g_f2.d_mod_d_txt  = (uint16_t *)upload_dev_bytes(dp + doff, 18432 * 3072 * 2); doff += 18432 * 3072 * 2;
    g_f2.d_mod_s      = (uint16_t *)upload_dev_bytes(dp + doff, 9216 * 3072 * 2);  doff += 9216 * 3072 * 2;
    g_f2.d_norm_out_w = (uint16_t *)upload_dev_bytes(dp + doff, 6144 * 3072 * 2);  doff += 6144 * 3072 * 2;
    g_f2.d_proj_out_w = (uint16_t *)upload_dev_bytes(dp + doff, 128 * 3072 * 2);   doff += 128 * 3072 * 2;
    upload_hg_blob(dev, dp + doff, g_f2.lut16_u8, &g_f2.ctx_emb); doff += ctx_len;

    for (int b = 0; b < 5; b++) {
        f2_double_blk_t *B = &g_f2.dbl[b];
        B->d_nq  = (float *)upload_dev_bytes(dp + doff, 128 * 4); doff += 128 * 4;
        B->d_nk  = (float *)upload_dev_bytes(dp + doff, 128 * 4); doff += 128 * 4;
        B->d_naq = (float *)upload_dev_bytes(dp + doff, 128 * 4); doff += 128 * 4;
        B->d_nak = (float *)upload_dev_bytes(dp + doff, 128 * 4); doff += 128 * 4;
        uint32_t ml[12];
        memcpy(ml, dp + doff, 48); doff += 48;
        void ** slots[12] = {
            &B->to_q, &B->to_k, &B->to_v, &B->to_out,
            &B->add_q, &B->add_k, &B->add_v, &B->to_add_out,
            &B->ff_in, &B->ff_out, &B->ffc_in, &B->ffc_out
        };
        for (int i = 0; i < 12; i++) { upload_hg_blob(dev, dp + doff, g_f2.lut16_u8, slots[i]); doff += ml[i]; }
    }
    for (int s = 0; s < 20; s++) {
        f2_single_blk_t *S = &g_f2.sgl[s];
        S->d_nq = (float *)upload_dev_bytes(dp + doff, 128 * 4); doff += 128 * 4;
        S->d_nk = (float *)upload_dev_bytes(dp + doff, 128 * 4); doff += 128 * 4;
        uint32_t sl[2];
        memcpy(sl, dp + doff, 8); doff += 8;
        upload_hg_blob(dev, dp + doff, g_f2.lut16_u8, &S->to_qkv_mlp); doff += sl[0];
        upload_hg_blob(dev, dp + doff, g_f2.lut16_u8, &S->to_out);     doff += sl[1];
    }
    free(dp);

    /* 3. Load `vae_decoder.bin` */
    size_t v_sz = 0;
    snprintf(path, sizeof(path), "%s/vae_decoder.bin", model_dir);
    uint8_t *vp = read_file_all(path, &v_sz);
    if (!vp || memcmp(vp, "F2VD", 4) != 0) { free(vp); return -5; }
    uint32_t hlen = 0;
    memcpy(&hlen, vp + 4, 4);
    char *hj = (char *)calloc(1, hlen + 1);
    memcpy(hj, vp + 8, hlen);
    const uint8_t *vbody = vp + 8 + hlen;

    g_f2.d_bn_mean = (float *)upload_vae_tensor(hj, vbody, "bn.running_mean");
    g_f2.d_bn_var  = (float *)upload_vae_tensor(hj, vbody, "bn.running_var");
    load_f2_conv(hj, vbody, "post_quant_conv", 32, 32, 1, 1, &g_f2.post_quant_conv);
    load_f2_conv(hj, vbody, "decoder.conv_in", 512, 32, 3, 3, &g_f2.dec_conv_in);
    load_f2_conv(hj, vbody, "decoder.conv_out", 3, 128, 3, 3, &g_f2.dec_conv_out);
    g_f2.d_conv_norm_out_w = (float *)upload_vae_tensor(hj, vbody, "decoder.conv_norm_out.weight");
    g_f2.d_conv_norm_out_b = (float *)upload_vae_tensor(hj, vbody, "decoder.conv_norm_out.bias");

    load_f2_resnet(hj, vbody, "decoder.mid_block.resnets.0", 512, 512, &g_f2.mid_res[0]);
    load_f2_resnet(hj, vbody, "decoder.mid_block.resnets.1", 512, 512, &g_f2.mid_res[1]);
    g_f2.d_mid_gn_w = (float *)upload_vae_tensor(hj, vbody, "decoder.mid_block.attentions.0.group_norm.weight");
    g_f2.d_mid_gn_b = (float *)upload_vae_tensor(hj, vbody, "decoder.mid_block.attentions.0.group_norm.bias");
    g_f2.d_mid_qw   = (uint16_t *)upload_vae_tensor(hj, vbody, "decoder.mid_block.attentions.0.to_q.weight");
    g_f2.d_mid_qb   = (float *)upload_vae_tensor(hj, vbody, "decoder.mid_block.attentions.0.to_q.bias");
    g_f2.d_mid_kw   = (uint16_t *)upload_vae_tensor(hj, vbody, "decoder.mid_block.attentions.0.to_k.weight");
    g_f2.d_mid_kb   = (float *)upload_vae_tensor(hj, vbody, "decoder.mid_block.attentions.0.to_k.bias");
    g_f2.d_mid_vw   = (uint16_t *)upload_vae_tensor(hj, vbody, "decoder.mid_block.attentions.0.to_v.weight");
    g_f2.d_mid_vb   = (float *)upload_vae_tensor(hj, vbody, "decoder.mid_block.attentions.0.to_v.bias");
    g_f2.d_mid_ow   = (uint16_t *)upload_vae_tensor(hj, vbody, "decoder.mid_block.attentions.0.to_out.0.weight");
    g_f2.d_mid_ob   = (float *)upload_vae_tensor(hj, vbody, "decoder.mid_block.attentions.0.to_out.0.bias");

    int up_ci[4] = {512, 512, 512, 256};
    int up_co[4] = {512, 512, 256, 128};
    for (int u = 0; u < 4; u++) {
        for (int r = 0; r < 3; r++) {
            char rp[128];
            snprintf(rp, sizeof(rp), "decoder.up_blocks.%d.resnets.%d", u, r);
            load_f2_resnet(hj, vbody, rp, (r == 0) ? up_ci[u] : up_co[u], up_co[u], &g_f2.up_res[u][r]);
        }
        if (u < 3) {
            char up_p[128];
            snprintf(up_p, sizeof(up_p), "decoder.up_blocks.%d.upsamplers.0.conv", u);
            load_f2_conv(hj, vbody, up_p, up_co[u], up_co[u], 3, 3, &g_f2.up_conv[u]);
        }
    }
    free(hj);
    free(vp);

    /* Scratch for max `S = 8192` tokens x `K = 16384` + Stream Memory Pool caching */
    cudaMemPool_t mempool;
    if (cudaDeviceGetDefaultMemPool(&mempool, dev) == cudaSuccess) {
        uint64_t thresh = 6ULL * 1024ULL * 1024ULL * 1024ULL;
        cudaMemPoolSetAttribute(mempool, cudaMemPoolAttrReleaseThreshold, &thresh);
    }
    cudaMalloc(&g_f2.d_xq,  8192u * 16384u);
    cudaMalloc(&g_f2.d_xsc, 8192u * 128u * sizeof(float));
    g_f2.ready = 1;
    return 0;
}

/* Host HG4 single-row lookup for `Qwen3-4B` token embeddings (`2560` dim) */
static void host_decode_te_embed_row(int tok_id, float *out_row) {
    const uint8_t *p = g_f2.h_te_emb_blob;
    const float *pd = (const float *)(p + 8);
    const uint16_t *sc16 = (const uint16_t *)(p + 8 + 2560 * 4);
    const uint8_t *tl = p + 8 + 2560 * 4 + (size_t)151936 * 20 * 2;
    int rg = tok_id >> 4, r = tok_id & 15;
    float lut_f[16];
    for (int i = 0; i < 16; i++) lut_f[i] = (float)((int)g_f2.lut16_u8[i] - 128);
    for (int b = 0; b < 20; b++) {
        uint16_t sh = sc16[((size_t)rg * 20 + b) * 16 + r];
        uint32_t sgn = ((uint32_t)(sh & 0x8000u)) << 16;
        uint32_t exp = (sh >> 10) & 0x1Fu, mnt = sh & 0x03FFu;
        uint32_t u = (exp == 0) ? sgn : (sgn | ((exp + 112u) << 23) | (mnt << 13));
        float sc; memcpy(&sc, &u, 4);
        const uint8_t *tb = tl + ((size_t)rg * 20 + b) * 1024;
        float wr[128];
        for (int s = 0; s < 16; s++) {
            const uint8_t *sd = tb + s * 64 + r * 4;
            for (int j = 0; j < 4; j++) {
                wr[s * 8 + j]     = lut_f[sd[j] & 0x0Fu] * sc;
                wr[s * 8 + 4 + j] = lut_f[sd[j] >> 4]    * sc;
            }
        }
        for (int h = 1; h < 128; h <<= 1)
            for (int j = 0; j < 128; j += (h << 1))
                for (int k = 0; k < h; k++) {
                    float a = wr[j + k], bv = wr[j + h + k];
                    wr[j + k] = a + bv; wr[j + h + k] = a - bv;
                }
        for (int i = 0; i < 128; i++) out_row[b * 128 + i] = wr[i] * 0.08838834764831845f * pd[b * 128 + i];
    }
}

static void run_f2_conv2d(const f2_conv_t *c, const float *d_x, float *d_y, int H, int W, cudaStream_t st) {
    int pad = (c->kh == 3) ? 1 : 0;
    dim3 grid((unsigned int)((c->co + 63) / 64), (unsigned int)((H * W + 63) / 64));
    k_m_conv2d_implicit_tc_bf16<<<grid, 128, 0, st>>>(d_x, c->d_w, c->d_b, d_y, c->ci, c->co, H, W, c->kh, c->kw, pad);
}

static void run_f2_resnet(const f2_resnet_t *r, const float *d_in, float *d_out, float *d_tmp1, float *d_tmp2, int ci, int co, int H, int W, cudaStream_t st) {
    int dev = g_f2.dev;
    int HW  = H * W;
    hg_cuda_groupnorm_silu_dev_f32(dev, d_in, r->d_n1_w, r->d_n1_b, d_tmp1, 1, ci, HW, 32, 1e-6f, 1);
    run_f2_conv2d(&r->c1, d_tmp1, d_tmp2, H, W, st);
    hg_cuda_groupnorm_silu_dev_f32(dev, d_tmp2, r->d_n2_w, r->d_n2_b, d_tmp1, 1, co, HW, 32, 1e-6f, 1);
    run_f2_conv2d(&r->c2, d_tmp1, d_out, H, W, st);
    if (r->has_sc) {
        run_f2_conv2d(&r->sc, d_in, d_tmp1, H, W, st);
        k_m_add_inplace<<<(co * HW + 255) / 256, 256, 0, st>>>(d_out, d_tmp1, co * HW);
    } else {
        k_m_add_inplace<<<(co * HW + 255) / 256, 256, 0, st>>>(d_out, d_in, co * HW);
    }
}

/* Build 4D axial `(cos, sin)` table `[S_tot, 128]` (`axes_dims_rope = [32, 32, 32, 32]`, `theta = 2000.0`) */
static void build_flux2_rope_tables(int txt_len, int h_lat, int w_lat, float *h_cos, float *h_sin) {
    int img_len = h_lat * w_lat;
    int S = txt_len + img_len;
    double inv_f[16];
    for (int i = 0; i < 16; i++) inv_f[i] = 1.0 / pow(2000.0, (double)(2 * i) / 32.0);
    for (int s = 0; s < S; s++) {
        double coords[4] = {0.0, 0.0, 0.0, 0.0};
        if (s < txt_len) {
            coords[3] = (double)s; /* txt_ids: (0, 0, 0, l) */
        } else {
            int ip = s - txt_len;
            coords[1] = (double)(ip / w_lat); /* img_ids: (0, h, w, 0) */
            coords[2] = (double)(ip % w_lat);
        }
        for (int ax = 0; ax < 4; ax++) {
            for (int i = 0; i < 16; i++) {
                double ang = coords[ax] * inv_f[i];
                float cs = (float)cos(ang), sn = (float)sin(ang);
                int base = s * 128 + ax * 32 + 2 * i;
                h_cos[base + 0] = cs; h_cos[base + 1] = cs;
                h_sin[base + 0] = sn; h_sin[base + 1] = sn;
            }
        }
    }
}

/*Deterministic Box-Muller Gaussian PRNG so C11/CUDA needs zero external curand/torch dependencies!*/
static void fill_normal_noise(float *buf, size_t n, uint64_t seed) {
    uint64_t st = seed ? seed : 0x9E3779B97F4A7C15ULL;
    auto next_u01 = [&]() -> double {
        st += 0x9E3779B97F4A7C15ULL;
        uint64_t z = st;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        z = z ^ (z >> 31);
        return ((double)(z >> 11) + 0.5) * (1.0 / 9007199254740992.0);
    };
    for (size_t i = 0; i < n; i += 2) {
        double u1 = next_u01(), u2 = next_u01();
        double r  = sqrt(-2.0 * log(u1));
        double th = 6.28318530717958647692 * u2;
        buf[i] = (float)(r * cos(th));
        if (i + 1 < n) buf[i + 1] = (float)(r * sin(th));
    }
}

/* Exact right-padded causal GQA (`k <= min(q, valid_txt_len - 1)`) for `Qwen3-4B` (`T=512, Hq=32, Hkv=8, hd=128`) */
__global__ void k_m_qwen3_gqa_masked(
    const float * __restrict__ Q, const float * __restrict__ K, const float * __restrict__ V,
    float * __restrict__ O, int T, int valid_len, int Hq, int Hkv, float scale
) {
    int q_idx = blockIdx.x, h = blockIdx.y, tid = threadIdx.x; /* 128 threads -> 1 float/thread! */
    if (q_idx >= T || h >= Hq || tid >= 128) return;
    int hkv = h / (Hq / Hkv);
    int k_max = (q_idx < valid_len) ? q_idx : (valid_len - 1);
    if (k_max < 0) k_max = 0;

    float qv = Q[((size_t)q_idx * Hq + h) * 128 + tid];
    float ov = 0.0f, m_i = -1e30f, l_i = 0.0f;
    __shared__ float s_w[4];
    int lane = tid & 31, wid = tid >> 5;

    for (int k_idx = 0; k_idx <= k_max; k_idx++) {
        float kv = __ldg(&K[((size_t)k_idx * Hkv + hkv) * 128 + tid]);
        float dot = qv * kv;
        for (int m = 16; m > 0; m >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, m);
        if (lane == 0) s_w[wid] = dot;
        __syncthreads();
        float sc = (s_w[0] + s_w[1] + s_w[2] + s_w[3]) * scale;
        float mn = fmaxf(m_i, sc);
        float al = expf(m_i - mn), wt = expf(sc - mn);
        l_i = l_i * al + wt;
        m_i = mn;
        ov  = ov * al + wt * __ldg(&V[((size_t)k_idx * Hkv + hkv) * 128 + tid]);
        __syncthreads();
    }
    O[((size_t)q_idx * Hq + h) * 128 + tid] = ov / (l_i + 1e-12f);
}

__global__ void k_m_add_row_bias(float * __restrict__ x, const float * __restrict__ bias, float scale, int rows, int cols) {
    int idx = blockIdx.x * 256 + threadIdx.x;
    if (idx >= rows * cols) return;
    int r = idx / cols, c = idx % cols;
    x[(size_t)r * cols + c] += scale * bias[c];
}

MEDIA_API int hg_flux2_set_l39_cond_bias(const float *h_bias_7680, float scale) {
    if (!h_bias_7680 || scale == 0.0f) {
        g_f2.has_l39_bias = 0;
        g_f2.l39_bias_scale = 0.0f;
        return 0;
    }
    memcpy(g_f2.h_l39_bias_7680, h_bias_7680, 7680u * sizeof(float));
    g_f2.l39_bias_scale = scale;
    g_f2.has_l39_bias = 1;
    return 1;
}

MEDIA_API int hg_flux2_generate_rgb_u8(
    const int *token_ids, int txt_len, int valid_txt_len,
    int height, int width, int num_steps, uint64_t seed,
    const float *optional_init_latents_packed, /* optional [img_seq, 128] for golden parity vs PyTorch! */
    uint8_t *out_rgb_u8, double *out_te_ms, double *out_dit_ms, double *out_vae_ms
) {
    if (!g_f2.ready || txt_len <= 0 || height % 16 != 0 || width % 16 != 0 || num_steps <= 0) return -1;
    if (valid_txt_len <= 0 || valid_txt_len > txt_len) valid_txt_len = txt_len;
    int dev = g_f2.dev;
    cudaSetDevice(dev);
    cudaStream_t st = hg_cuda_get_device_stream(dev);

    /* ---------- STAGE 1: Qwen3-4B 27-Layer HG4 Text Encoder (`layers 9, 18, 27` -> `[txt_len, 7680]`) ---------- */
    cudaEvent_t ev0, ev1, ev2, ev3;
    cudaEventCreate(&ev0); cudaEventCreate(&ev1); cudaEventCreate(&ev2); cudaEventCreate(&ev3);
    cudaEventRecord(ev0, st);

    float *h_emb = (float *)malloc((size_t)txt_len * 2560 * sizeof(float));
    for (int t = 0; t < txt_len; t++) host_decode_te_embed_row(token_ids[t], h_emb + (size_t)t * 2560);

    float *d_te_x = NULL, *d_te_u = NULL, *d_te_q = NULL, *d_te_k = NULL, *d_te_v = NULL;
    float *d_te_att = NULL, *d_te_o = NULL, *d_te_g = NULL, *d_te_up = NULL, *d_ctx_7680 = NULL;
    cudaMallocAsync(&d_te_x,     (size_t)txt_len * 2560 * sizeof(float), st);
    cudaMallocAsync(&d_te_u,     (size_t)txt_len * 2560 * sizeof(float), st);
    cudaMallocAsync(&d_te_q,     (size_t)txt_len * 4096 * sizeof(float), st);
    cudaMallocAsync(&d_te_k,     (size_t)txt_len * 1024 * sizeof(float), st);
    cudaMallocAsync(&d_te_v,     (size_t)txt_len * 1024 * sizeof(float), st);
    cudaMallocAsync(&d_te_att,   (size_t)txt_len * 4096 * sizeof(float), st);
    cudaMallocAsync(&d_te_o,     (size_t)txt_len * 2560 * sizeof(float), st);
    cudaMallocAsync(&d_te_g,     (size_t)txt_len * 9728 * sizeof(float), st);
    cudaMallocAsync(&d_te_up,    (size_t)txt_len * 9728 * sizeof(float), st);
    cudaMallocAsync(&d_ctx_7680, (size_t)txt_len * 7680 * sizeof(float), st);
    cudaMemcpyAsync(d_te_x, h_emb, (size_t)txt_len * 2560 * sizeof(float), cudaMemcpyHostToDevice, st);
    free(h_emb);

    float *d_te_snaps[3] = {NULL, NULL, NULL};
    for (int i = 0; i < 3; i++) cudaMallocAsync(&d_te_snaps[i], (size_t)txt_len * 2560 * sizeof(float), st);

    for (int l = 0; l < 27; l++) {
        f2_te_layer_t *L = &g_f2.te_layers[l];
        k_m_rmsnorm_affine<<<txt_len, 256, 0, st>>>(d_te_x, L->d_in_ln, d_te_u, txt_len, 2560, 1e-6f);
        hg_cuda_media_gemm_dev_f32(L->q, d_te_u, d_te_q, txt_len, g_f2.d_xq, g_f2.d_xsc);
        hg_cuda_media_gemm_dev_f32(L->k, d_te_u, d_te_k, txt_len, g_f2.d_xq, g_f2.d_xsc);
        hg_cuda_media_gemm_dev_f32(L->v, d_te_u, d_te_v, txt_len, g_f2.d_xq, g_f2.d_xsc);
        k_m_qwen3_qk_norm_rope<<<dim3(32 + 8, (unsigned int)txt_len), 128, 0, st>>>(
            d_te_q, d_te_k, L->d_qn, L->d_kn, txt_len, 32, 8, 128, 1000000.0f, 1e-6f
        );
        k_m_qwen3_gqa_masked<<<dim3((unsigned int)txt_len, 32), 128, 0, st>>>(
            d_te_q, d_te_k, d_te_v, d_te_att, txt_len, valid_txt_len, 32, 8, 1.0f / sqrtf(128.0f)
        );
        hg_cuda_media_gemm_dev_f32(L->o, d_te_att, d_te_o, txt_len, g_f2.d_xq, g_f2.d_xsc);
        k_m_add_inplace<<<(txt_len * 2560 + 255) / 256, 256, 0, st>>>(d_te_x, d_te_o, txt_len * 2560);

        k_m_rmsnorm_affine<<<txt_len, 256, 0, st>>>(d_te_x, L->d_post_ln, d_te_u, txt_len, 2560, 1e-6f);
        hg_cuda_media_gemm_dev_f32(L->gate, d_te_u, d_te_g,  txt_len, g_f2.d_xq, g_f2.d_xsc);
        hg_cuda_media_gemm_dev_f32(L->up,   d_te_u, d_te_up, txt_len, g_f2.d_xq, g_f2.d_xsc);
        k_m_swiglu_pair<<<(txt_len * 9728 + 255) / 256, 256, 0, st>>>(d_te_g, d_te_up, d_te_g, txt_len * 9728);
        hg_cuda_media_gemm_dev_f32(L->down, d_te_g, d_te_o,  txt_len, g_f2.d_xq, g_f2.d_xsc);
        k_m_add_inplace<<<(txt_len * 2560 + 255) / 256, 256, 0, st>>>(d_te_x, d_te_o, txt_len * 2560);

        /* `output.hidden_states[9, 18, 27]` = outputs of `layers[8, 17, 26]`! */
        if (l == 8)  cudaMemcpyAsync(d_te_snaps[0], d_te_x, (size_t)txt_len * 2560 * sizeof(float), cudaMemcpyDeviceToDevice, st);
        if (l == 17) cudaMemcpyAsync(d_te_snaps[1], d_te_x, (size_t)txt_len * 2560 * sizeof(float), cudaMemcpyDeviceToDevice, st);
        if (l == 26) cudaMemcpyAsync(d_te_snaps[2], d_te_x, (size_t)txt_len * 2560 * sizeof(float), cudaMemcpyDeviceToDevice, st);
    }

    /* Concatenate `[snap0, snap1, snap2]` per token -> `[txt_len, 7680]` */
    float *d_tmp_5120 = NULL;
    cudaMallocAsync(&d_tmp_5120, (size_t)txt_len * 5120 * sizeof(float), st);
    k_m_concat_cols<<<(txt_len * 5120 + 255) / 256, 256, 0, st>>>(d_te_snaps[0], 2560, d_te_snaps[1], 2560, d_tmp_5120, txt_len);
    k_m_concat_cols<<<(txt_len * 7680 + 255) / 256, 256, 0, st>>>(d_tmp_5120, 5120, d_te_snaps[2], 2560, d_ctx_7680, txt_len);
    cudaFreeAsync(d_tmp_5120, st);
    if (g_f2.has_l39_bias && g_f2.l39_bias_scale != 0.0f && valid_txt_len > 0) {
        float *d_b7680 = NULL;
        cudaMallocAsync(&d_b7680, 7680u * sizeof(float), st);
        cudaMemcpyAsync(d_b7680, g_f2.h_l39_bias_7680, 7680u * sizeof(float), cudaMemcpyHostToDevice, st);
        k_m_add_row_bias<<<(valid_txt_len * 7680 + 255) / 256, 256, 0, st>>>(
            d_ctx_7680, d_b7680, g_f2.l39_bias_scale, valid_txt_len, 7680
        );
        cudaFreeAsync(d_b7680, st);
        g_f2.has_l39_bias = 0;
    }
    for (int i = 0; i < 3; i++) cudaFreeAsync(d_te_snaps[i], st);
    cudaFreeAsync(d_te_x, st); cudaFreeAsync(d_te_u, st); cudaFreeAsync(d_te_q, st); cudaFreeAsync(d_te_k, st); cudaFreeAsync(d_te_v, st);
    cudaFreeAsync(d_te_att, st); cudaFreeAsync(d_te_o, st); cudaFreeAsync(d_te_g, st); cudaFreeAsync(d_te_up, st);
    cudaEventRecord(ev1, st);

    /* ---------- STAGE 2: 4-Step `Flux2Transformer2DModel` (`HG8` INT8 Tensor Core + Sage-HG FA2) ---------- */
    int h_lat   = height / 16; /* 64 for 1024px (after 2x2 patchify of H/8 x W/8!) */
    int w_lat   = width  / 16; /* 64 for 1024px */
    int img_len = h_lat * w_lat; /* 4096 */
    int S_tot   = txt_len + img_len;
    const int D = 3072;

    float *h_cos = (float *)malloc((size_t)S_tot * 128 * sizeof(float));
    float *h_sin = (float *)malloc((size_t)S_tot * 128 * sizeof(float));
    build_flux2_rope_tables(txt_len, h_lat, w_lat, h_cos, h_sin);
    float *d_cos = NULL, *d_sin = NULL;
    cudaMallocAsync(&d_cos, (size_t)S_tot * 128 * sizeof(float), st);
    cudaMallocAsync(&d_sin, (size_t)S_tot * 128 * sizeof(float), st);
    cudaMemcpyAsync(d_cos, h_cos, (size_t)S_tot * 128 * sizeof(float), cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(d_sin, h_sin, (size_t)S_tot * 128 * sizeof(float), cudaMemcpyHostToDevice, st);
    free(h_cos); free(h_sin);

    float *d_lat = NULL;
    cudaMallocAsync(&d_lat, (size_t)img_len * 128 * sizeof(float), st);
    if (optional_init_latents_packed) {
        cudaMemcpyAsync(d_lat, optional_init_latents_packed, (size_t)img_len * 128 * sizeof(float), cudaMemcpyHostToDevice, st);
    } else {
        float *h_noise = (float *)malloc((size_t)img_len * 128 * sizeof(float));
        fill_normal_noise(h_noise, (size_t)img_len * 128, seed);
        cudaMemcpyAsync(d_lat, h_noise, (size_t)img_len * 128 * sizeof(float), cudaMemcpyHostToDevice, st);
        free(h_noise);
    }

    /* Empirical mu & shifted Euler sigmas (`FlowMatchEulerDiscreteScheduler`) */
    double a1 = 8.73809524e-05, b1 = 1.89833333, a2 = 0.00016927, b2 = 0.45666666;
    double mu = 0.0;
    if (img_len > 4300) {
        mu = a2 * img_len + b2;
    } else {
        double m_200 = a2 * img_len + b2, m_10 = a1 * img_len + b1;
        double a_s = (m_200 - m_10) / 190.0;
        mu = a_s * num_steps + (m_200 - 200.0 * a_s);
    }
    double emu = exp(mu);
    float sigmas[65];
    for (int i = 0; i < num_steps; i++) {
        double raw_s = 1.0 - (double)i * (1.0 - 1.0 / (double)num_steps) / (double)(num_steps > 1 ? (num_steps - 1) : 1);
        if (num_steps == 1) raw_s = 1.0;
        sigmas[i] = (float)(emu / (emu + (1.0 / raw_s - 1.0)));
    }
    sigmas[num_steps] = 0.0f;

    /* Allocate DiT workspace */
    float *d_img = NULL, *d_txt = NULL, *d_cat = NULL, *d_nrm_i = NULL, *d_nrm_t = NULL;
    float *d_Q = NULL, *d_K = NULL, *d_V = NULL, *d_att = NULL;
    float *d_proj27k = NULL, *d_mlp_act = NULL, *d_cat12k = NULL, *d_out3k = NULL, *d_out_t3k = NULL, *d_ff18k = NULL;
    float *d_t_sin = NULL, *d_temb = NULL, *d_temb_silu = NULL, *d_mod_di = NULL, *d_mod_dt = NULL, *d_mod_sg = NULL, *d_mod_out = NULL, *d_vel = NULL;

    cudaMallocAsync(&d_img,      (size_t)img_len * D * sizeof(float), st);
    cudaMallocAsync(&d_txt,      (size_t)txt_len * D * sizeof(float), st);
    cudaMallocAsync(&d_cat,      (size_t)S_tot   * D * sizeof(float), st);
    cudaMallocAsync(&d_nrm_i,    (size_t)S_tot   * D * sizeof(float), st);
    cudaMallocAsync(&d_nrm_t,    (size_t)txt_len * D * sizeof(float), st);
    cudaMallocAsync(&d_Q,        (size_t)S_tot   * D * sizeof(float), st);
    cudaMallocAsync(&d_K,        (size_t)S_tot   * D * sizeof(float), st);
    cudaMallocAsync(&d_V,        (size_t)S_tot   * D * sizeof(float), st);
    cudaMallocAsync(&d_att,      (size_t)S_tot   * D * sizeof(float), st);
    cudaMallocAsync(&d_proj27k,  (size_t)S_tot   * 27648 * sizeof(float), st);
    cudaMallocAsync(&d_mlp_act,  (size_t)S_tot   * 9216  * sizeof(float), st);
    cudaMallocAsync(&d_cat12k,   (size_t)S_tot   * 12288 * sizeof(float), st);
    cudaMallocAsync(&d_out3k,    (size_t)S_tot   * D * sizeof(float), st);
    cudaMallocAsync(&d_out_t3k,  (size_t)txt_len * D * sizeof(float), st);
    cudaMallocAsync(&d_ff18k,    (size_t)img_len * 18432 * sizeof(float), st);
    cudaMallocAsync(&d_t_sin,    256 * sizeof(float), st);
    cudaMallocAsync(&d_temb,     D * sizeof(float), st);
    cudaMallocAsync(&d_temb_silu,D * sizeof(float), st);
    cudaMallocAsync(&d_mod_di,   18432 * sizeof(float), st);
    cudaMallocAsync(&d_mod_dt,   18432 * sizeof(float), st);
    cudaMallocAsync(&d_mod_sg,   9216  * sizeof(float), st);
    cudaMallocAsync(&d_mod_out,  6144  * sizeof(float), st);
    cudaMallocAsync(&d_vel,      (size_t)img_len * 128 * sizeof(float), st);

    for (int step = 0; step < num_steps; step++) {
        float sigma = sigmas[step];
        float t_val = sigma * 1000.0f;

        /* Sinusoidal `Timesteps(256, flip_sin_to_cos=True)` */
        float h_tsin[256];
        for (int i = 0; i < 128; i++) {
            double ang = (double)t_val * exp(-log(10000.0) * (double)i / 128.0);
            h_tsin[i]       = (float)cos(ang);
            h_tsin[128 + i] = (float)sin(ang);
        }
        cudaMemcpyAsync(d_t_sin, h_tsin, 256 * sizeof(float), cudaMemcpyHostToDevice, st);

        /* `temb = linear_2(silu(linear_1(t_sin)))` */
        k_m_dense_bf16_gemv_gemm<<<dim3(D, 1), 256, 0, st>>>(g_f2.d_t_lin1, NULL, d_t_sin, d_temb, 1, D, 256);
        k_m_silu_copy<<<(D + 255) / 256, 256, 0, st>>>(d_temb, d_temb_silu, D);
        k_m_dense_bf16_gemv_gemm<<<dim3(D, 1), 256, 0, st>>>(g_f2.d_t_lin2, NULL, d_temb_silu, d_temb, 1, D, D);
        k_m_silu_copy<<<(D + 255) / 256, 256, 0, st>>>(d_temb, d_temb_silu, D);

        k_m_dense_bf16_gemv_gemm<<<dim3(18432, 1), 256, 0, st>>>(g_f2.d_mod_d_img, NULL, d_temb_silu, d_mod_di, 1, 18432, D);
        k_m_dense_bf16_gemv_gemm<<<dim3(18432, 1), 256, 0, st>>>(g_f2.d_mod_d_txt, NULL, d_temb_silu, d_mod_dt, 1, 18432, D);
        k_m_dense_bf16_gemv_gemm<<<dim3(9216,  1), 256, 0, st>>>(g_f2.d_mod_s,     NULL, d_temb_silu, d_mod_sg, 1, 9216,  D);

        /* `x_embedder` & `context_embedder` */
        k_m_dense_tc_bf16<<<dim3((D + 31) / 32, (unsigned int)((img_len + 31) / 32)), 128, 0, st>>>(g_f2.d_x_emb, NULL, d_lat, d_img, img_len, D, 128);
        hg_cuda_media_gemm_dev_f32(g_f2.ctx_emb, d_ctx_7680, d_txt, txt_len, g_f2.d_xq, g_f2.d_xsc);

        /* 5 Double-Stream Blocks */
        const float *sh_msa = d_mod_di + 0 * D, *sc_msa = d_mod_di + 1 * D, *gt_msa = d_mod_di + 2 * D;
        const float *sh_mlp = d_mod_di + 3 * D, *sc_mlp = d_mod_di + 4 * D, *gt_mlp = d_mod_di + 5 * D;
        const float *cs_msa = d_mod_dt + 0 * D, *cc_msa = d_mod_dt + 1 * D, *cg_msa = d_mod_dt + 2 * D;
        const float *cs_mlp = d_mod_dt + 3 * D, *cc_mlp = d_mod_dt + 4 * D, *cg_mlp = d_mod_dt + 5 * D;

        for (int b = 0; b < 5; b++) {
            f2_double_blk_t *B = &g_f2.dbl[b];
            hg_cuda_adaln_dev_f32(dev, d_img, sc_msa, sh_msa, d_nrm_i, 1, img_len, D, 1e-6f, 0);
            hg_cuda_adaln_dev_f32(dev, d_txt, cc_msa, cs_msa, d_nrm_t, 1, txt_len, D, 1e-6f, 0);

            /* Txt QKV in `[0 .. txt_len)`, Img QKV in `[txt_len .. S_tot)` */
            hg_cuda_media_gemm_dev_f32(B->add_q, d_nrm_t, d_Q, txt_len, g_f2.d_xq, g_f2.d_xsc);
            hg_cuda_media_gemm_dev_f32(B->add_k, d_nrm_t, d_K, txt_len, g_f2.d_xq, g_f2.d_xsc);
            hg_cuda_media_gemm_dev_f32(B->add_v, d_nrm_t, d_V, txt_len, g_f2.d_xq, g_f2.d_xsc);

            float *d_Qi = d_Q + (size_t)txt_len * D;
            float *d_Ki = d_K + (size_t)txt_len * D;
            float *d_Vi = d_V + (size_t)txt_len * D;
            hg_cuda_media_gemm_dev_f32(B->to_q, d_nrm_i, d_Qi, img_len, g_f2.d_xq, g_f2.d_xsc);
            hg_cuda_media_gemm_dev_f32(B->to_k, d_nrm_i, d_Ki, img_len, g_f2.d_xq, g_f2.d_xsc);
            hg_cuda_media_gemm_dev_f32(B->to_v, d_nrm_i, d_Vi, img_len, g_f2.d_xq, g_f2.d_xsc);

            k_m_flux2_qk_norm_rope<<<dim3(48, (unsigned int)txt_len), 128, 0, st>>>(
                d_Q, d_K, B->d_naq, B->d_nak, d_cos, d_sin, txt_len, 24, 128, 1e-6f
            );
            k_m_flux2_qk_norm_rope<<<dim3(48, (unsigned int)img_len), 128, 0, st>>>(
                d_Qi, d_Ki, B->d_nq, B->d_nk, d_cos + (size_t)txt_len * 128, d_sin + (size_t)txt_len * 128, img_len, 24, 128, 1e-6f
            );

            hg_cuda_sage_flash_attn_dev_f32(dev, d_Q, d_K, d_V, d_att, 1, S_tot, S_tot, 24, 24, 128, 1.0f / sqrtf(128.0f), 0);

            hg_cuda_media_gemm_dev_f32(B->to_add_out, d_att, d_out_t3k, txt_len, g_f2.d_xq, g_f2.d_xsc);
            hg_cuda_media_gemm_dev_f32(B->to_out, d_att + (size_t)txt_len * D, d_out3k, img_len, g_f2.d_xq, g_f2.d_xsc);

            k_m_gated_res_add<<<(txt_len * D + 255) / 256, 256, 0, st>>>(d_txt, d_out_t3k, cg_msa, txt_len, D);
            k_m_gated_res_add<<<(img_len * D + 255) / 256, 256, 0, st>>>(d_img, d_out3k,   gt_msa, img_len, D);

            /* Img SwiGLU FF */
            hg_cuda_adaln_dev_f32(dev, d_img, sc_mlp, sh_mlp, d_nrm_i, 1, img_len, D, 1e-6f, 0);
            hg_cuda_media_gemm_dev_f32(B->ff_in, d_nrm_i, d_ff18k, img_len, g_f2.d_xq, g_f2.d_xsc);
            k_m_flux2_swiglu_split<<<(img_len * 9216 + 255) / 256, 256, 0, st>>>(d_ff18k, d_mlp_act, img_len, 9216);
            hg_cuda_media_gemm_dev_f32(B->ff_out, d_mlp_act, d_out3k, img_len, g_f2.d_xq, g_f2.d_xsc);
            k_m_gated_res_add<<<(img_len * D + 255) / 256, 256, 0, st>>>(d_img, d_out3k, gt_mlp, img_len, D);

            /* Txt SwiGLU FF */
            hg_cuda_adaln_dev_f32(dev, d_txt, cc_mlp, cs_mlp, d_nrm_t, 1, txt_len, D, 1e-6f, 0);
            hg_cuda_media_gemm_dev_f32(B->ffc_in, d_nrm_t, d_ff18k, txt_len, g_f2.d_xq, g_f2.d_xsc);
            k_m_flux2_swiglu_split<<<(txt_len * 9216 + 255) / 256, 256, 0, st>>>(d_ff18k, d_mlp_act, txt_len, 9216);
            hg_cuda_media_gemm_dev_f32(B->ffc_out, d_mlp_act, d_out_t3k, txt_len, g_f2.d_xq, g_f2.d_xsc);
            k_m_gated_res_add<<<(txt_len * D + 255) / 256, 256, 0, st>>>(d_txt, d_out_t3k, cg_mlp, txt_len, D);
        }

        /* Concatenate `[txt, img]` -> `d_cat` (`[S_tot, D]`) for 20 Single-Stream Blocks */
        cudaMemcpyAsync(d_cat, d_txt, (size_t)txt_len * D * sizeof(float), cudaMemcpyDeviceToDevice, st);
        cudaMemcpyAsync(d_cat + (size_t)txt_len * D, d_img, (size_t)img_len * D * sizeof(float), cudaMemcpyDeviceToDevice, st);

        const float *s_sh = d_mod_sg + 0 * D, *s_sc = d_mod_sg + 1 * D, *s_gt = d_mod_sg + 2 * D;
        for (int s = 0; s < 20; s++) {
            f2_single_blk_t *S = &g_f2.sgl[s];
            hg_cuda_adaln_dev_f32(dev, d_cat, s_sc, s_sh, d_nrm_i, 1, S_tot, D, 1e-6f, 0);
            hg_cuda_media_gemm_dev_f32(S->to_qkv_mlp, d_nrm_i, d_proj27k, S_tot, g_f2.d_xq, g_f2.d_xsc);
            k_m_single_split_qkv_mlp<<<(S_tot * 9216 + 255) / 256, 256, 0, st>>>(d_proj27k, d_Q, d_K, d_V, d_mlp_act, S_tot);
            k_m_flux2_qk_norm_rope<<<dim3(48, (unsigned int)S_tot), 128, 0, st>>>(
                d_Q, d_K, S->d_nq, S->d_nk, d_cos, d_sin, S_tot, 24, 128, 1e-6f
            );
            hg_cuda_sage_flash_attn_dev_f32(dev, d_Q, d_K, d_V, d_att, 1, S_tot, S_tot, 24, 24, 128, 1.0f / sqrtf(128.0f), 0);
            k_m_concat_cols<<<(S_tot * 12288 + 255) / 256, 256, 0, st>>>(d_att, D, d_mlp_act, 9216, d_cat12k, S_tot);
            hg_cuda_media_gemm_dev_f32(S->to_out, d_cat12k, d_out3k, S_tot, g_f2.d_xq, g_f2.d_xsc);
            k_m_gated_res_add<<<(S_tot * D + 255) / 256, 256, 0, st>>>(d_cat, d_out3k, s_gt, S_tot, D);
        }

        /* `AdaLayerNormContinuous`: `linear(silu(temb))` -> `(scale, shift)` (note `AdaLayerNormContinuous` chunks `(scale, shift)`!) */
        k_m_dense_bf16_gemv_gemm<<<dim3(6144, 1), 256, 0, st>>>(g_f2.d_norm_out_w, NULL, d_temb_silu, d_mod_out, 1, 6144, D);
        hg_cuda_adaln_dev_f32(dev, d_cat + (size_t)txt_len * D, d_mod_out, d_mod_out + D, d_nrm_i, 1, img_len, D, 1e-6f, 0);
        k_m_dense_tc_bf16<<<dim3(128 / 32, (unsigned int)((img_len + 31) / 32)), 128, 0, st>>>(g_f2.d_proj_out_w, NULL, d_nrm_i, d_vel, img_len, 128, D);

        /* Euler Flow Step: `latents = latents + (sigma_next - sigma) * noise_pred` */
        float dt_sig = sigmas[step + 1] - sigma;
        /* Inline scaled residual update via `k_m_gated_res_add` with broadcast scalar or simple loop */
        float h_gate128[128];
        for (int i = 0; i < 128; i++) h_gate128[i] = dt_sig;
        cudaMemcpyAsync(d_t_sin, h_gate128, 128 * sizeof(float), cudaMemcpyHostToDevice, st);
        k_m_gated_res_add<<<(img_len * 128 + 255) / 256, 256, 0, st>>>(d_lat, d_vel, d_t_sin, img_len, 128);
    }

    cudaFreeAsync(d_ctx_7680, st); cudaFreeAsync(d_cos, st); cudaFreeAsync(d_sin, st);
    cudaFreeAsync(d_img, st); cudaFreeAsync(d_txt, st); cudaFreeAsync(d_cat, st); cudaFreeAsync(d_nrm_i, st); cudaFreeAsync(d_nrm_t, st);
    cudaFreeAsync(d_Q, st); cudaFreeAsync(d_K, st); cudaFreeAsync(d_V, st); cudaFreeAsync(d_att, st);
    cudaFreeAsync(d_proj27k, st); cudaFreeAsync(d_mlp_act, st); cudaFreeAsync(d_cat12k, st); cudaFreeAsync(d_out3k, st); cudaFreeAsync(d_out_t3k, st); cudaFreeAsync(d_ff18k, st);
    cudaFreeAsync(d_t_sin, st); cudaFreeAsync(d_temb, st); cudaFreeAsync(d_temb_silu, st); cudaFreeAsync(d_mod_di, st); cudaFreeAsync(d_mod_dt, st); cudaFreeAsync(d_mod_sg, st); cudaFreeAsync(d_mod_out, st); cudaFreeAsync(d_vel, st);
    cudaEventRecord(ev2, st);

    /* ---------- STAGE 3: Unpack + BN De-standardize + Unpatchify + Tensor-Core `AutoencoderKLFlux2` Decode ---------- */
    float *h_lat_buf = (float *)malloc((size_t)img_len * 128 * sizeof(float));
    float h_bn_m[128], h_bn_v[128];
    cudaMemcpyAsync(h_lat_buf, d_lat,        (size_t)img_len * 128 * sizeof(float), cudaMemcpyDeviceToHost, st);
    cudaMemcpyAsync(h_bn_m, g_f2.d_bn_mean, 128 * sizeof(float), cudaMemcpyDeviceToHost, st);
    cudaMemcpyAsync(h_bn_v, g_f2.d_bn_var,  128 * sizeof(float), cudaMemcpyDeviceToHost, st);
    cudaStreamSynchronize(st);
    cudaFreeAsync(d_lat, st);

    int H8 = h_lat * 2, W8 = w_lat * 2; /* 128 x 128 */
    float *h_z32 = (float *)malloc((size_t)32 * H8 * W8 * sizeof(float));
    for (int py = 0; py < h_lat; py++) {
        for (int px = 0; px < w_lat; px++) {
            const float *tok = h_lat_buf + ((size_t)py * w_lat + px) * 128;
            for (int c = 0; c < 32; c++) {
                for (int dy = 0; dy < 2; dy++) {
                    for (int dx = 0; dx < 2; dx++) {
                        int ch128 = c * 4 + dy * 2 + dx;
                        float std_v = sqrtf(h_bn_v[ch128] + 1e-4f);
                        float val = tok[ch128] * std_v + h_bn_m[ch128];
                        h_z32[((size_t)c * H8 + (py * 2 + dy)) * W8 + (px * 2 + dx)] = val;
                    }
                }
            }
        }
    }
    free(h_lat_buf);

    size_t max_vae_f = (size_t)256 * height * width; /* max `[256, 1024, 1024]` or `[512, 512, 512]` = 512 MB! */
    float *d_va = NULL, *d_vb = NULL, *d_vt1 = NULL, *d_vt2 = NULL;
    cudaMallocAsync(&d_va,  max_vae_f * sizeof(float), st);
    cudaMallocAsync(&d_vb,  max_vae_f * sizeof(float), st);
    cudaMallocAsync(&d_vt1, max_vae_f * sizeof(float), st);
    cudaMallocAsync(&d_vt2, max_vae_f * sizeof(float), st);
    cudaMemcpyAsync(d_va, h_z32, (size_t)32 * H8 * W8 * sizeof(float), cudaMemcpyHostToDevice, st);
    free(h_z32);

    run_f2_conv2d(&g_f2.post_quant_conv, d_va, d_vb, H8, W8, st);
    run_f2_conv2d(&g_f2.dec_conv_in,     d_vb, d_va, H8, W8, st);

    /* Mid block: ResNet0 -> MidAttn -> ResNet1 */
    run_f2_resnet(&g_f2.mid_res[0], d_va, d_vb, d_vt1, d_vt2, 512, 512, H8, W8, st);
    int HW8 = H8 * W8;
    hg_cuda_groupnorm_silu_dev_f32(dev, d_vb, g_f2.d_mid_gn_w, g_f2.d_mid_gn_b, d_vt1, 1, 512, HW8, 32, 1e-6f, 0);
    k_m_nchw_to_nhwc<<<(512 * HW8 + 255) / 256, 256, 0, st>>>(d_vt1, d_vt2, 512, HW8);

    float *d_mq = NULL, *d_mk = NULL, *d_mv = NULL;
    uint16_t *d_mk_bf16 = NULL, *d_mvt_bf16 = NULL;
    cudaMallocAsync(&d_mq,       (size_t)HW8 * 512 * sizeof(float), st);
    cudaMallocAsync(&d_mk,       (size_t)HW8 * 512 * sizeof(float), st);
    cudaMallocAsync(&d_mv,       (size_t)HW8 * 512 * sizeof(float), st);
    cudaMallocAsync(&d_mk_bf16,  (size_t)HW8 * 512 * sizeof(uint16_t), st);
    cudaMallocAsync(&d_mvt_bf16, (size_t)512 * HW8 * sizeof(uint16_t), st);
    dim3 mid_g(512 / 32, (unsigned int)((HW8 + 31) / 32));
    k_m_dense_tc_bf16<<<mid_g, 128, 0, st>>>(g_f2.d_mid_qw, g_f2.d_mid_qb, d_vt2, d_mq, HW8, 512, 512);
    k_m_dense_tc_bf16<<<mid_g, 128, 0, st>>>(g_f2.d_mid_kw, g_f2.d_mid_kb, d_vt2, d_mk, HW8, 512, 512);
    k_m_dense_tc_bf16<<<mid_g, 128, 0, st>>>(g_f2.d_mid_vw, g_f2.d_mid_vb, d_vt2, d_mv, HW8, 512, 512);
    /* Tensor-Core `Q @ K^T` into `d_vt1 [HW8, HW8]` + row softmax + Tensor-Core `P @ V` into `d_mq`! */
    k_m_f32_to_bf16_arr<<<(HW8 * 512 + 255) / 256, 256, 0, st>>>(d_mk, d_mk_bf16, HW8 * 512);
    k_m_transpose_f32_to_bf16<<<(HW8 * 512 + 255) / 256, 256, 0, st>>>(d_mv, d_mvt_bf16, HW8, 512);
    dim3 qk_g((unsigned int)((HW8 + 31) / 32), (unsigned int)((HW8 + 31) / 32));
    k_m_dense_tc_bf16<<<qk_g, 128, 0, st>>>(d_mk_bf16, NULL, d_mq, d_vt1, HW8, HW8, 512);
    k_m_row_softmax_scale<<<(unsigned int)HW8, 256, 0, st>>>(d_vt1, HW8, HW8, 1.0f / sqrtf(512.0f));
    k_m_dense_tc_bf16<<<mid_g, 128, 0, st>>>(d_mvt_bf16, NULL, d_vt1, d_mq, HW8, 512, HW8);
    k_m_dense_tc_bf16<<<mid_g, 128, 0, st>>>(g_f2.d_mid_ow, g_f2.d_mid_ob, d_mq, d_vt2, HW8, 512, 512);
    k_m_nhwc_to_nchw<<<(512 * HW8 + 255) / 256, 256, 0, st>>>(d_vt2, d_vt1, 512, HW8);
    k_m_add_inplace<<<(512 * HW8 + 255) / 256, 256, 0, st>>>(d_vb, d_vt1, 512 * HW8);
    cudaFreeAsync(d_mq, st); cudaFreeAsync(d_mk, st); cudaFreeAsync(d_mv, st);
    cudaFreeAsync(d_mk_bf16, st); cudaFreeAsync(d_mvt_bf16, st);

    run_f2_resnet(&g_f2.mid_res[1], d_vb, d_va, d_vt1, d_vt2, 512, 512, H8, W8, st);

    /* 4 UpDecoderBlocks */
    int cur_h = H8, cur_w = W8;
    int up_ci[4] = {512, 512, 512, 256};
    int up_co[4] = {512, 512, 256, 128};
    for (int u = 0; u < 4; u++) {
        for (int r = 0; r < 3; r++) {
            int ci = (r == 0) ? up_ci[u] : up_co[u];
            run_f2_resnet(&g_f2.up_res[u][r], d_va, d_vb, d_vt1, d_vt2, ci, up_co[u], cur_h, cur_w, st);
            float *sw = d_va; d_va = d_vb; d_vb = sw;
        }
        if (u < 3) {
            int tot_u = up_co[u] * (cur_h * 2) * (cur_w * 2);
            k_m_upsample2x_nchw<<<(tot_u + 255) / 256, 256, 0, st>>>(d_va, d_vb, up_co[u], cur_h, cur_w);
            cur_h *= 2; cur_w *= 2;
            run_f2_conv2d(&g_f2.up_conv[u], d_vb, d_va, cur_h, cur_w, st);
        }
    }

    int HW_out = height * width;
    hg_cuda_groupnorm_silu_dev_f32(dev, d_va, g_f2.d_conv_norm_out_w, g_f2.d_conv_norm_out_b, d_vb, 1, 128, HW_out, 32, 1e-6f, 1);
    run_f2_conv2d(&g_f2.dec_conv_out, d_vb, d_va, height, width, st);

    uint8_t *d_rgb = NULL;
    cudaMallocAsync(&d_rgb, (size_t)HW_out * 3, st);
    k_m_vae_to_rgb_u8<<<(HW_out + 255) / 256, 256, 0, st>>>(d_va, d_rgb, HW_out);
    cudaEventRecord(ev3, st);
    cudaMemcpyAsync(out_rgb_u8, d_rgb, (size_t)HW_out * 3, cudaMemcpyDeviceToHost, st);
    cudaFreeAsync(d_rgb, st); cudaFreeAsync(d_va, st); cudaFreeAsync(d_vb, st); cudaFreeAsync(d_vt1, st); cudaFreeAsync(d_vt2, st);
    cudaStreamSynchronize(st);

    float ms_te = 0.0f, ms_dit = 0.0f, ms_vae = 0.0f;
    cudaEventElapsedTime(&ms_te,  ev0, ev1);
    cudaEventElapsedTime(&ms_dit, ev1, ev2);
    cudaEventElapsedTime(&ms_vae, ev2, ev3);
    if (out_te_ms)  *out_te_ms  = (double)ms_te;
    if (out_dit_ms) *out_dit_ms = (double)ms_dit;
    if (out_vae_ms) *out_vae_ms = (double)ms_vae;

    cudaEventDestroy(ev0); cudaEventDestroy(ev1); cudaEventDestroy(ev2); cudaEventDestroy(ev3);
    return 0;
}
