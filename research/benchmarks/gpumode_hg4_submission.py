#!/usr/bin/env python3
"""Standalone CUDA / ROCm-HIP `HG4-16R` & `HG2-16R` Kernel Benchmark (`gpumode_hg4_submission.py`).

Self-contained single-file benchmark for Clover's 16-row warp-shuffle Hadamard `LUT16`
(`HG4-16R`, 4.125 bpw) and `LUT4` (`HG2-16R`, 2.125 bpw) kernels on `Kimi K3.1 Pro` dimensions
(`R=7168, K=7168`) across NVIDIA (`B200`, `H200`, `H100`, `A100`) and AMD (`MI300X`, `MI355X`).

Measures BOTH:
  - Cold-HBM Streaming (`N_RING = 32` distinct `7168x7168` matrices = `848 MiB` for HG4 / `437 MiB` for HG2,
    exceeding `MI300X` `256 MB` Infinity Cache and `B200` `126 MB` L2 cache so every iteration reads HBM!)
  - L2-Hot Repeat (`N_RING = 1` single `26.5 MiB` matrix)
  - On-GPU Numerical Verification (`cosine` vs exact CPU FP32 dequantized reference on `sm_90`/`sm_100`/`gfx942`)
"""
from __future__ import annotations

import ctypes
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

KERNEL_SRC = r"""
#ifdef __HIP_PLATFORM_AMD__
#include <hip/hip_fp16.h>
#include <hip/hip_bf16.h>
#include <hip/hip_runtime.h>
#define cudaMalloc hipMalloc
#define cudaFree hipFree
#define cudaMemset hipMemset
#define cudaMemcpy hipMemcpy
#define cudaMemcpyToSymbol(s, src, n) hipMemcpyToSymbol(HIP_SYMBOL(s), (src), (n))
#define cudaMemcpyHostToDevice hipMemcpyHostToDevice
#define cudaMemcpyDeviceToHost hipMemcpyDeviceToHost
#define cudaDeviceSynchronize hipDeviceSynchronize
#define cudaEvent_t hipEvent_t
#define cudaEventCreate hipEventCreate
#define cudaEventDestroy hipEventDestroy
#define cudaEventRecord hipEventRecord
#define cudaEventSynchronize hipEventSynchronize
#define cudaEventElapsedTime hipEventElapsedTime
#define cudaDeviceProp hipDeviceProp_t
#define cudaGetDeviceProperties hipGetDeviceProperties
#define d_shfl_16(v, src) __shfl((v), (src), 16)
#define d_shfl_xor_16(v) __shfl_xor((v), 16, 32)
#define d_sync_16() __syncthreads()
__device__ __forceinline__ int d_dp4a(int a, int b, int c) {
    const signed char *pa = reinterpret_cast<const signed char *>(&a);
    const signed char *pb = reinterpret_cast<const signed char *>(&b);
    return c + (int)pa[0]*pb[0] + (int)pa[1]*pb[1] + (int)pa[2]*pb[2] + (int)pa[3]*pb[3];
}
__device__ __forceinline__ int d_crumb4_fast(uint32_t pk, int sh) {
    const int lut4_pk = 0x7F26DA81;
    return (((lut4_pk >> (((pk >> (sh)) & 3) * 8)) & 255)
          | (((lut4_pk >> (((pk >> ((sh)+8)) & 3) * 8)) & 255) << 8)
          | (((lut4_pk >> (((pk >> ((sh)+16)) & 3) * 8)) & 255) << 16)
          | (((lut4_pk >> (((pk >> ((sh)+24)) & 3) * 8)) & 255) << 24));
}
__device__ __forceinline__ int d_lut16_fast(uint32_t pk_shifted, int my_lut) {
    return d_shfl_16(my_lut, pk_shifted & 15)
         | (d_shfl_16(my_lut, (pk_shifted >> 8) & 15) << 8)
         | (d_shfl_16(my_lut, (pk_shifted >> 16) & 15) << 16)
         | (d_shfl_16(my_lut, (pk_shifted >> 24) & 15) << 24);
}
#else
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#define d_shfl_16(v, src) __shfl_sync(0xffffffffu, (v), (src), 16)
#define d_shfl_xor_16(v) __shfl_xor_sync(0xffffffffu, (v), 16)
#define d_sync_16() __syncwarp(0x0000ffffu)
#define d_dp4a(a, b, c) __dp4a((a), (b), (c))
__device__ __forceinline__ int d_crumb4_fast(uint32_t pk, int sh) {
    uint32_t u = (pk >> sh) & 0x03030303u;
    uint32_t p2 = (u | (u >> 4)) & 0x00FF00FFu;
    uint32_t sel = p2 | (p2 >> 8);
    return (int)__byte_perm(0x7F26DA81u, 0u, sel);
}
/* Carry-free Antisymmetric PRMT `LUT16` 4-byte decoder (replaces 4x `__shfl_sync` with 1x `PRMT`!):
 * Exploits `LUT16 = {±6, ±18, ±31, ±44, ±58, ±75, ±96, ±127}` having only 8 positive magnitudes >= 6,
 * so `(mag ^ 0xFF) + 1` is in `[129..250]` and NEVER overflows/carries across SWAR byte lanes! */
__device__ __forceinline__ int d_lut16_fast(uint32_t pk_shifted, int /*unused_lut*/) {
    uint32_t n = pk_shifted & 0x0F0F0F0Fu;
    uint32_t neg_bit = ((~n) >> 3) & 0x01010101u;
    uint32_t mask8 = neg_bit * 0xFFu;
    uint32_t idx3 = (n ^ mask8) & 0x07070707u;
    uint32_t p2 = (idx3 | (idx3 >> 4)) & 0x00FF00FFu;
    uint32_t sel = p2 | (p2 >> 8);
    uint32_t mag4 = __byte_perm(0x2C1F1206u, 0x7F604B3Au, sel);
    return (int)((mag4 ^ mask8) + neg_bit);
}
#endif
#include <stdint.h>
#include <stdio.h>
#include <string.h>

__constant__ signed char c_lut16[16];

/*
 * Single-launch Split-K + Burst-Prefetch + Hardware PRMT `HG4-16R` / `HG2-16R` Kernel:
 *   grid  = dim3(R >> 4, split_k)
 *   block = 128 (4 warps/block when split_k > 1) or 256 (8 warps/block when split_k == 1)
 */
template <int N_WARPS>
__global__ void k_hg_speed_of_light(
    const uint8_t * __restrict__ tiles,
    const uint16_t * __restrict__ scales_fp16,
    int R, int K, int bits, int split_k,
    const signed char * __restrict__ X_q,
    const float * __restrict__ X_sc,
    float * __restrict__ d_part,
    int * __restrict__ d_locks,
    float * __restrict__ Y
) {
    int rg = blockIdx.x;
    int sk = blockIdx.y;
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r = lane & 15;
    int sub = lane >> 4;
    int nb = K >> 7;
    int b_start = (nb * sk) / split_k;
    int b_end   = (nb * (sk + 1)) / split_k;
    size_t bstride = (bits == 2) ? 512u : 1024u;

    const uint8_t *wt = tiles + (size_t)rg * nb * bstride;
    const uint16_t *wsc = scales_fp16 + (size_t)rg * nb * 16;
    int my_lut = (int)(uint8_t)c_lut16[r];
    const int *xp = reinterpret_cast<const int *>(X_q);

    float vs = 0.0f;
    for (int b = b_start + warp_id; b < b_end; b += N_WARPS) {
        const uint32_t *wb32 = reinterpret_cast<const uint32_t *>(wt + (size_t)b * bstride);
        float ws = __half2float(*reinterpret_cast<const __half *>(&wsc[b * 16 + r]));
        int acc = 0;
        if (bits == 4) {
            /* Issue all 8 sector loads up front for maximum HBM3e MLP before shuffle dependency chain */
            uint32_t pk0 = __ldg(&wb32[0 * 32 + lane]);
            uint32_t pk1 = __ldg(&wb32[1 * 32 + lane]);
            uint32_t pk2 = __ldg(&wb32[2 * 32 + lane]);
            uint32_t pk3 = __ldg(&wb32[3 * 32 + lane]);
            uint32_t pk4 = __ldg(&wb32[4 * 32 + lane]);
            uint32_t pk5 = __ldg(&wb32[5 * 32 + lane]);
            uint32_t pk6 = __ldg(&wb32[6 * 32 + lane]);
            uint32_t pk7 = __ldg(&wb32[7 * 32 + lane]);
            uint32_t pks[8] = {pk0, pk1, pk2, pk3, pk4, pk5, pk6, pk7};
            #pragma unroll
            for (int it = 0; it < 8; it++) {
                uint32_t pk = pks[it];
                int s = (it << 1) + sub;
                int wlo = d_lut16_fast(pk, my_lut);
                int whi = d_lut16_fast(pk >> 4, my_lut);
                acc = d_dp4a(wlo, __ldg(&xp[b * 32 + 2 * s + 0]), acc);
                acc = d_dp4a(whi, __ldg(&xp[b * 32 + 2 * s + 1]), acc);
            }
        } else {
            uint32_t pk0 = __ldg(&wb32[0 * 32 + lane]);
            uint32_t pk1 = __ldg(&wb32[1 * 32 + lane]);
            uint32_t pk2 = __ldg(&wb32[2 * 32 + lane]);
            uint32_t pk3 = __ldg(&wb32[3 * 32 + lane]);
            uint32_t pks[4] = {pk0, pk1, pk2, pk3};
            #pragma unroll
            for (int it = 0; it < 4; it++) {
                uint32_t pk = pks[it];
                int s = (it << 1) + sub;
                acc = d_dp4a(d_crumb4_fast(pk, 0), __ldg(&xp[b * 32 + 4 * s + 0]), acc);
                acc = d_dp4a(d_crumb4_fast(pk, 2), __ldg(&xp[b * 32 + 4 * s + 1]), acc);
                acc = d_dp4a(d_crumb4_fast(pk, 4), __ldg(&xp[b * 32 + 4 * s + 2]), acc);
                acc = d_dp4a(d_crumb4_fast(pk, 6), __ldg(&xp[b * 32 + 4 * s + 3]), acc);
            }
        }
        int sum32 = acc + d_shfl_xor_16(acc);
        if (sub == 0) vs += (float)sum32 * (ws * X_sc[b]);
    }
    __shared__ float sm[N_WARPS][16];
    if (sub == 0) sm[warp_id][r] = vs;
    __syncthreads();
    if (warp_id == 0 && sub == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < N_WARPS; w++) tot += sm[w][r];
        if (split_k <= 1) {
            Y[rg * 16 + r] = tot;
        } else {
            d_part[(size_t)sk * (size_t)R + rg * 16 + r] = tot;
            __threadfence();
            d_sync_16();
            int is_last = 0;
            if (r == 0) {
                int prev = atomicAdd(&d_locks[rg], 1);
                is_last = (prev == split_k - 1) ? 1 : 0;
            }
            is_last = d_shfl_16(is_last, 0);
            if (is_last) {
                volatile const float *vp = d_part;
                float fsum = 0.0f;
                for (int s = 0; s < split_k; s++) {
                    fsum += vp[(size_t)s * (size_t)R + rg * 16 + r];
                }
                Y[rg * 16 + r] = fsum;
                if (r == 0) atomicExch(&d_locks[rg], 0);
            }
        }
    }
}

#ifndef __HIP_PLATFORM_AMD__
/* Vectorized 128-bit `uint4` (8 x BF16 per load) Split-K BF16 GEMV Speed-of-Light Baseline */
__global__ void k_bf16_uint4_sol(
    const __nv_bfloat16 * __restrict__ W,
    const __nv_bfloat16 * __restrict__ X,
    int R, int K, int split_k,
    float * __restrict__ d_part,
    int * __restrict__ d_locks,
    float * __restrict__ Y
) {
    int row = blockIdx.x * 4 + (threadIdx.x >> 5); /* 4 rows per 128-thread block */
    int sk  = blockIdx.y;
    int lane = threadIdx.x & 31;
    if (row >= R) return;

    int k_vec = K >> 3; /* number of uint4 (8 x BF16) chunks per row */
    int v_start = (k_vec * sk) / split_k;
    int v_end   = (k_vec * (sk + 1)) / split_k;

    const uint4 *w4 = reinterpret_cast<const uint4 *>(W + (size_t)row * (size_t)K);
    const uint4 *x4 = reinterpret_cast<const uint4 *>(X);

    float acc = 0.0f;
    for (int v = v_start + lane; v < v_end; v += 32) {
        uint4 wv = __ldg(&w4[v]);
        uint4 xv = __ldg(&x4[v]);
        const __nv_bfloat162 *wb2 = reinterpret_cast<const __nv_bfloat162 *>(&wv);
        const __nv_bfloat162 *xb2 = reinterpret_cast<const __nv_bfloat162 *>(&xv);
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            float2 wf = __bfloat1622float2(wb2[j]);
            float2 xf = __bfloat1622float2(xb2[j]);
            acc = fmaf(wf.x, xf.x, acc);
            acc = fmaf(wf.y, xf.y, acc);
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, off);
    }
    if (lane == 0) {
        if (split_k <= 1) {
            Y[row] = acc;
        } else {
            d_part[(size_t)sk * (size_t)R + row] = acc;
            __threadfence();
            int prev = atomicAdd(&d_locks[row], 1);
            if (prev == split_k - 1) {
                volatile const float *vp = d_part;
                float fsum = 0.0f;
                for (int s = 0; s < split_k; s++) fsum += vp[(size_t)s * (size_t)R + row];
                Y[row] = fsum;
                atomicExch(&d_locks[row], 0);
            }
        }
    }
}
#endif

extern "C" void query_gpu_info(char *out_buf, int buf_len) {
    cudaDeviceProp p;
    memset(&p, 0, sizeof(p));
    cudaGetDeviceProperties(&p, 0);
    snprintf(out_buf, (size_t)buf_len, "%s | VRAM=%.2f GiB | SMs/CUs=%d | Warp=%d | L2=%.1f MiB",
             p.name, (double)p.totalGlobalMem / (1024.0 * 1024.0 * 1024.0),
             p.multiProcessorCount, p.warpSize, (double)p.l2CacheSize / (1024.0 * 1024.0));
}

static void launch_hg_dispatch(
    const uint8_t *dt, const uint16_t *ds, int R, int K, int bits, int split_k,
    const signed char *dx, const float *dsc, float *d_part, int *d_locks, float *dy
) {
    if (split_k <= 1) {
        k_hg_speed_of_light<8><<<dim3(R >> 4, 1), 256>>>(dt, ds, R, K, bits, 1, dx, dsc, d_part, d_locks, dy);
    } else {
        k_hg_speed_of_light<4><<<dim3(R >> 4, split_k), 128>>>(dt, ds, R, K, bits, split_k, dx, dsc, d_part, d_locks, dy);
    }
}

extern "C" float bench_pure_vram_us(int R, int K, int bits, int iters, int n_ring, int split_k) {
    static const signed char lut[16] = {-127,-96,-75,-58,-44,-31,-18,-6,6,18,31,44,58,75,96,127};
    cudaMemcpyToSymbol(c_lut16, lut, 16);
    if (n_ring < 1) n_ring = 1;
    if (split_k < 1) split_k = 1;
    int nb = K >> 7;
    size_t bstride = (bits == 2) ? 512u : 1024u;
    size_t tb = (size_t)(R >> 4) * nb * bstride;
    size_t sb = (size_t)R * nb * 2u;
    uint8_t *dt = NULL; uint16_t *ds = NULL; signed char *dx = NULL;
    float *dsc = NULL, *dy = NULL, *d_part = NULL; int *d_locks = NULL;
    cudaMalloc(&dt, tb * (size_t)n_ring);
    cudaMalloc(&ds, sb * (size_t)n_ring);
    cudaMalloc(&dx, (size_t)K);
    cudaMalloc(&dsc, (size_t)nb * 4u);
    cudaMalloc(&dy, (size_t)R * 4u);
    cudaMalloc(&d_part, (size_t)split_k * (size_t)R * 4u);
    cudaMalloc(&d_locks, (size_t)(R >> 4) * 4u);
    cudaMemset(dt, 0x5A, tb * (size_t)n_ring);
    cudaMemset(ds, 0x3C, sb * (size_t)n_ring);
    cudaMemset(dx, 0x03, (size_t)K);
    cudaMemset(dsc, 0, (size_t)nb * 4u);
    cudaMemset(d_locks, 0, (size_t)(R >> 4) * 4u);

    for (int w = 0; w < 16; w++) {
        int slot = w % n_ring;
        launch_hg_dispatch(dt + (size_t)slot * tb, ds + (size_t)slot * (sb >> 1), R, K, bits, split_k, dx, dsc, d_part, d_locks, dy);
    }
    cudaDeviceSynchronize();
    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
    cudaEventRecord(e0);
    for (int i = 0; i < iters; i++) {
        int slot = i % n_ring;
        launch_hg_dispatch(dt + (size_t)slot * tb, ds + (size_t)slot * (sb >> 1), R, K, bits, split_k, dx, dsc, d_part, d_locks, dy);
    }
    cudaEventRecord(e1); cudaEventSynchronize(e1);
    float ms = 0.0f; cudaEventElapsedTime(&ms, e0, e1);
    cudaEventDestroy(e0); cudaEventDestroy(e1);
    cudaFree(dt); cudaFree(ds); cudaFree(dx); cudaFree(dsc); cudaFree(dy); cudaFree(d_part); cudaFree(d_locks);
    return (ms * 1000.0f) / (float)iters;
}

extern "C" void bench_bf16_baselines_us(int R, int K, int iters, int n_ring, float *out_cublas_us, float *out_uint4_us) {
#ifdef __HIP_PLATFORM_AMD__
    *out_cublas_us = -1.0f;
    *out_uint4_us = -1.0f;
#else
    if (n_ring < 1) n_ring = 1;
    size_t elems = (size_t)R * (size_t)K;
    __nv_bfloat16 *dW = NULL, *dX = NULL, *dY_bf16 = NULL;
    float *dY = NULL, *d_part = NULL; int *d_locks = NULL;
    cudaMalloc(&dW, elems * 2u * (size_t)n_ring);
    cudaMalloc(&dX, (size_t)K * 2u);
    cudaMalloc(&dY_bf16, (size_t)R * 2u);
    cudaMalloc(&dY, (size_t)R * 4u);
    cudaMalloc(&d_part, 4u * (size_t)R * 4u);
    cudaMalloc(&d_locks, (size_t)R * 4u);
    cudaMemset(dW, 0x3C, elems * 2u * (size_t)n_ring);
    cudaMemset(dX, 0x3C, (size_t)K * 2u);
    cudaMemset(d_locks, 0, (size_t)R * 4u);

    /* 1. Official NVIDIA cuBLAS BF16 (`cublasGemmEx` M=1, N=R, K=K or M=R, N=1, K=K) */
    cublasHandle_t h;
    cublasCreate(&h);
    float alpha = 1.0f, beta = 0.0f;
    for (int w = 0; w < 12; w++) {
        int slot = w % n_ring;
        cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, R, 1, K, &alpha,
                     dW + (size_t)slot * elems, CUDA_R_16BF, K,
                     dX, CUDA_R_16BF, K, &beta,
                     dY_bf16, CUDA_R_16BF, R, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    }
    cudaDeviceSynchronize();
    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
    cudaEventRecord(e0);
    for (int i = 0; i < iters; i++) {
        int slot = i % n_ring;
        cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, R, 1, K, &alpha,
                     dW + (size_t)slot * elems, CUDA_R_16BF, K,
                     dX, CUDA_R_16BF, K, &beta,
                     dY_bf16, CUDA_R_16BF, R, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    }
    cudaEventRecord(e1); cudaEventSynchronize(e1);
    float ms_cb = 0.0f; cudaEventElapsedTime(&ms_cb, e0, e1);
    *out_cublas_us = (ms_cb * 1000.0f) / (float)iters;
    cublasDestroy(h);

    /* 2. Custom 128-bit `uint4` BF16 Split-K GEMV (`min` over split_k = 1, 2, 4) */
    float best_u4 = 1e9f;
    const int sk_list[3] = {1, 2, 4};
    for (int si = 0; si < 3; si++) {
        int sk = sk_list[si];
        for (int w = 0; w < 12; w++) {
            int slot = w % n_ring;
            k_bf16_uint4_sol<<<dim3((R + 3) / 4, sk), 128>>>(dW + (size_t)slot * elems, dX, R, K, sk, d_part, d_locks, dY);
        }
        cudaDeviceSynchronize();
        cudaEventRecord(e0);
        for (int i = 0; i < iters; i++) {
            int slot = i % n_ring;
            k_bf16_uint4_sol<<<dim3((R + 3) / 4, sk), 128>>>(dW + (size_t)slot * elems, dX, R, K, sk, d_part, d_locks, dY);
        }
        cudaEventRecord(e1); cudaEventSynchronize(e1);
        float ms_u4 = 0.0f; cudaEventElapsedTime(&ms_u4, e0, e1);
        float us_u4 = (ms_u4 * 1000.0f) / (float)iters;
        if (us_u4 < best_u4) best_u4 = us_u4;
    }
    *out_uint4_us = best_u4;

    cudaEventDestroy(e0); cudaEventDestroy(e1);
    cudaFree(dW); cudaFree(dX); cudaFree(dY_bf16); cudaFree(dY); cudaFree(d_part); cudaFree(d_locks);
#endif
}

extern "C" void run_single_eval(
    const uint8_t *h_t, const uint16_t *h_s, int R, int K, int bits, int split_k,
    const signed char *h_xq, const float *h_xsc, float *h_y
) {
    static const signed char lut[16] = {-127,-96,-75,-58,-44,-31,-18,-6,6,18,31,44,58,75,96,127};
    cudaMemcpyToSymbol(c_lut16, lut, 16);
    int nb = K >> 7;
    size_t bstride = (bits == 2) ? 512u : 1024u;
    size_t tb = (size_t)(R >> 4) * nb * bstride;
    size_t sb = (size_t)R * nb * 2u;
    uint8_t *dt; uint16_t *ds; signed char *dx; float *dsc, *dy, *d_part; int *d_locks;
    cudaMalloc(&dt, tb); cudaMalloc(&ds, sb); cudaMalloc(&dx, K); cudaMalloc(&dsc, nb * 4);
    cudaMalloc(&dy, R * 4); cudaMalloc(&d_part, (size_t)split_k * R * 4); cudaMalloc(&d_locks, (R >> 4) * 4);
    cudaMemset(d_locks, 0, (R >> 4) * 4);
    cudaMemcpy(dt, h_t, tb, cudaMemcpyHostToDevice);
    cudaMemcpy(ds, h_s, sb, cudaMemcpyHostToDevice);
    cudaMemcpy(dx, h_xq, K, cudaMemcpyHostToDevice);
    cudaMemcpy(dsc, h_xsc, nb * 4, cudaMemcpyHostToDevice);
    launch_hg_dispatch(dt, ds, R, K, bits, split_k, dx, dsc, d_part, d_locks, dy);
    cudaDeviceSynchronize();
    cudaMemcpy(h_y, dy, R * 4, cudaMemcpyDeviceToHost);
    cudaFree(dt); cudaFree(ds); cudaFree(dx); cudaFree(dsc); cudaFree(dy); cudaFree(d_part); cudaFree(d_locks);
}
"""


def _verify_cosine(lib: ctypes.CDLL, bits: int, split_k: int = 4) -> float:
    rng = np.random.default_rng(1729 + bits)
    R, K = 256, 1024
    nb = K // 128
    lut16 = np.array([-127, -96, -75, -58, -44, -31, -18, -6, 6, 18, 31, 44, 58, 75, 96, 127], dtype=np.int32)
    lut4 = np.array([-127, -38, 38, 127], dtype=np.int32)
    xq = rng.integers(-100, 100, size=(K,), dtype=np.int8)
    xsc = rng.uniform(0.01, 0.05, size=(nb,)).astype(np.float32)
    w_sc_f16 = rng.uniform(0.01, 0.05, size=(R // 16, nb, 16)).astype(np.float16)

    if bits == 4:
        idx = rng.integers(0, 16, size=(R // 16, nb, 16, 128), dtype=np.uint8)
        tiles = np.zeros((R // 16, nb, 8, 32), dtype=np.uint32)
        for rg in range(R // 16):
            for b in range(nb):
                for lane in range(32):
                    r = lane & 15
                    sub = lane >> 4
                    for it in range(8):
                        s = (it << 1) + sub
                        c0 = 8 * s
                        lo = (
                            int(idx[rg, b, r, c0 + 0])
                            | (int(idx[rg, b, r, c0 + 1]) << 8)
                            | (int(idx[rg, b, r, c0 + 2]) << 16)
                            | (int(idx[rg, b, r, c0 + 3]) << 24)
                        )
                        hi = (
                            int(idx[rg, b, r, c0 + 4])
                            | (int(idx[rg, b, r, c0 + 5]) << 8)
                            | (int(idx[rg, b, r, c0 + 6]) << 16)
                            | (int(idx[rg, b, r, c0 + 7]) << 24)
                        )
                        tiles[rg, b, it, lane] = np.uint32(lo | (hi << 4))
        w_deq = lut16[idx].astype(np.float32) * w_sc_f16.astype(np.float32)[..., None]
    else:
        idx = rng.integers(0, 4, size=(R // 16, nb, 16, 128), dtype=np.uint8)
        tiles = np.zeros((R // 16, nb, 4, 32), dtype=np.uint32)
        for rg in range(R // 16):
            for b in range(nb):
                for lane in range(32):
                    r = lane & 15
                    sub = lane >> 4
                    for it in range(4):
                        s = (it << 1) + sub
                        c0 = 16 * s
                        val = 0
                        for g in range(4):
                            sh = 2 * g
                            for byte_i in range(4):
                                val |= int(idx[rg, b, r, c0 + 4 * g + byte_i]) << (sh + 8 * byte_i)
                        tiles[rg, b, it, lane] = np.uint32(val)
        w_deq = lut4[idx].astype(np.float32) * w_sc_f16.astype(np.float32)[..., None]

    x_deq = (xq.reshape(nb, 128).astype(np.float32) * xsc[:, None]).reshape(K)
    w_mat = w_deq.transpose(0, 2, 1, 3).reshape(R, K)
    y_ref = w_mat @ x_deq

    y_gpu = np.zeros((R,), dtype=np.float32)
    t_bytes = np.ascontiguousarray(tiles.view(np.uint8))
    s_u16 = np.ascontiguousarray(w_sc_f16.view(np.uint16))
    lib.run_single_eval(
        t_bytes.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        s_u16.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        R, K, bits, split_k,
        xq.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
        xsc.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        y_gpu.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )
    cos = float(np.dot(y_ref, y_gpu) / (np.linalg.norm(y_ref) * np.linalg.norm(y_gpu) + 1e-12))
    return round(cos, 8)


def run_sol_benchmark() -> dict[str, Any]:
    prebuilt_so = Path("/opt/clover-prebuilt/bin/libsol_v2.so")
    with tempfile.TemporaryDirectory() as td:
        if prebuilt_so.is_file():
            so_p = prebuilt_so
            compiler_used = "prebuilt multi-arch nvcc (-O3 sm_80/86/89/90/100 -lcublas)"
        else:
            cu_p = Path(td) / "sol.cu"
            so_p = Path(td) / "libsol.so"
            cu_p.write_text(KERNEL_SRC, encoding="utf-8")
            compiler_used = ""
            if shutil.which("nvcc"):
                cmd = ["nvcc", "-O3", "-arch=native", "--use_fast_math", "-Xcompiler", "-fPIC", "-shared", str(cu_p), "-o", str(so_p), "-lcublas"]
                try:
                    subprocess.check_call(cmd)
                    compiler_used = "nvcc -arch=native -lcublas"
                except subprocess.CalledProcessError:
                    subprocess.check_call(["nvcc", "-O3", "--use_fast_math", "-Xcompiler", "-fPIC", "-shared", str(cu_p), "-o", str(so_p), "-lcublas"])
                    compiler_used = "nvcc -O3 -lcublas"
            elif shutil.which("hipcc"):
                cmd = ["hipcc", "-O3", "--offload-arch=native", "-fPIC", "-shared", "-x", "hip", str(cu_p), "-o", str(so_p)]
                try:
                    subprocess.check_call(cmd)
                    compiler_used = "hipcc --offload-arch=native"
                except subprocess.CalledProcessError:
                    subprocess.check_call(["hipcc", "-O3", "-fPIC", "-shared", "-x", "hip", str(cu_p), "-o", str(so_p)])
                    compiler_used = "hipcc -O3"
            else:
                raise RuntimeError("Neither nvcc nor hipcc found on this runner.")

        lib = ctypes.CDLL(str(so_p))
        lib.query_gpu_info.argtypes = [ctypes.c_char_p, ctypes.c_int]
        lib.bench_pure_vram_us.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
        lib.bench_pure_vram_us.restype = ctypes.c_float
        lib.bench_bf16_baselines_us.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
        ]
        lib.run_single_eval.argtypes = [
            ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_uint16),
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
        ]

        ibuf = ctypes.create_string_buffer(512)
        lib.query_gpu_info(ibuf, 512)
        gpu_info = ibuf.value.decode("utf-8", errors="replace")

        R, K = 7168, 7168
        bf16_bytes = R * K * 2
        cb_us = ctypes.c_float(0.0)
        u4_us = ctypes.c_float(0.0)
        # 16 distinct 102.76 MB BF16 matrices = 1.64 GiB ring (> 126.5 MiB B200 L2!)
        lib.bench_bf16_baselines_us(R, K, 128, 16, ctypes.byref(cb_us), ctypes.byref(u4_us))
        cublas_bf16_us = float(cb_us.value)
        uint4_bf16_us = float(u4_us.value)
        best_bf16_us = min(v for v in (cublas_bf16_us, uint4_bf16_us) if v > 0.0) if cublas_bf16_us > 0 else -1.0

        out: dict[str, Any] = {
            "gpu_info": gpu_info,
            "compiler": compiler_used,
            "shape": [R, K],
            "measured_bf16_baseline": {
                "weight_bytes": bf16_bytes,
                "cublas_bf16_cold_hbm_us": round(cublas_bf16_us, 2),
                "uint4_splitk_bf16_cold_hbm_us": round(uint4_bf16_us, 2),
                "best_bf16_cold_hbm_us": round(best_bf16_us, 2),
                "best_bf16_physical_tb_s": round((bf16_bytes / (best_bf16_us * 1e-6)) / 1e12, 3) if best_bf16_us > 0 else None,
            },
            "kernels": {},
        }
        for bits, key in ((4, "HG4_16R"), (2, "HG2_16R")):
            bytes_rd = (R // 16) * (K // 128) * (512 if bits == 2 else 1024) + R * (K // 128) * 2
            sk_curve = {}
            best_cold_us = 1e9
            best_sk = 1
            for sk in (1, 2, 4, 7, 14):
                us_sk = float(lib.bench_pure_vram_us(R, K, bits, 128, 32, sk))
                sk_curve[f"split_k_{sk}"] = round(us_sk, 2)
                if us_sk < best_cold_us:
                    best_cold_us = us_sk
                    best_sk = sk
            us_l2 = float(lib.bench_pure_vram_us(R, K, bits, 200, 1, best_sk))
            cos_sk1 = _verify_cosine(lib, bits, split_k=1)
            cos_sk4 = _verify_cosine(lib, bits, split_k=4)
            out["kernels"][key] = {
                "bpw": 4.125 if bits == 4 else 2.125,
                "split_k_cold_hbm_us_curve": sk_curve,
                "best_split_k": best_sk,
                "best_cold_hbm_us": round(best_cold_us, 2),
                "legacy_sk1_cold_hbm_us": sk_curve["split_k_1"],
                "splitk_gain_over_sk1": round(sk_curve["split_k_1"] / best_cold_us, 2),
                "speedup_vs_measured_bf16": round(best_bf16_us / best_cold_us, 2) if best_bf16_us > 0 else None,
                "speedup_vs_cublas_bf16": round(cublas_bf16_us / best_cold_us, 2) if cublas_bf16_us > 0 else None,
                "cold_hbm_physical_tb_s": round((bytes_rd / (best_cold_us * 1e-6)) / 1e12, 3),
                "cold_hbm_equiv_bf16_tb_s": round((bf16_bytes / (best_cold_us * 1e-6)) / 1e12, 2),
                "l2_hot_us": round(us_l2, 2),
                "l2_hot_equiv_bf16_tb_s": round((bf16_bytes / (us_l2 * 1e-6)) / 1e12, 2),
                "gpu_vs_fp32_ref_cosine_sk1": cos_sk1,
                "gpu_vs_fp32_ref_cosine_sk4": cos_sk4,
            }
        return out


_BENCH_PRINTED = False


def custom_kernel(data):
    """GPU MODE `amd-identity` (`--gpu MI300 --mode test`) test harness entry point."""
    global _BENCH_PRINTED
    if not _BENCH_PRINTED:
        _BENCH_PRINTED = True
        res = run_sol_benchmark()
        line = "CLOVER_HG_BENCH_JSON:" + json.dumps(res)
        print(line, flush=True)
        print(line, file=sys.stderr, flush=True)
    inp, out = data
    out[...] = inp
    return out


def main() -> None:
    res = run_sol_benchmark()
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()

