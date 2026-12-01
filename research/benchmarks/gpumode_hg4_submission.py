#!/usr/bin/env python3
"""Standalone CUDA / ROCm-HIP `HG4-16R` & `HG2-16R` Kernel Benchmark for GPU MODE (`KernelBot`).

Self-contained single-file submission benchmarking Clover's 16-row warp-shuffle Hadamard `LUT16`
(`HG4-16R`) and `LUT4` (`HG2-16R`) kernels on `Kimi K3.1 Pro` dimensions (`R=7168, K=7168`) across
NVIDIA (`B200`, `H200`, `H100`, `A100`) and AMD (`MI300X`, `MI355X`) GPUs.
"""
from __future__ import annotations

import ctypes
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
import numpy as np

KERNEL_SRC = r"""
#ifdef __HIP_PLATFORM_AMD__
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#define cudaMalloc hipMalloc
#define cudaFree hipFree
#define cudaMemcpy hipMemcpy
#define cudaMemcpyToSymbol(s, src, n) hipMemcpyToSymbol(HIP_SYMBOL(s), (src), (n))
#define cudaMemcpyHostToDevice hipMemcpyHostToDevice
#define cudaDeviceSynchronize hipDeviceSynchronize
#define cudaEvent_t hipEvent_t
#define cudaEventCreate hipEventCreate
#define cudaEventRecord hipEventRecord
#define cudaEventSynchronize hipEventSynchronize
#define cudaEventElapsedTime hipEventElapsedTime
#define d_shfl_16(v, src) __shfl((v), (src), 16)
#define d_shfl_xor_16(v) __shfl_xor((v), 16, 32)
__device__ __forceinline__ int d_dp4a(int a, int b, int c) {
    const signed char *pa = reinterpret_cast<const signed char *>(&a);
    const signed char *pb = reinterpret_cast<const signed char *>(&b);
    return c + (int)pa[0]*pb[0] + (int)pa[1]*pb[1] + (int)pa[2]*pb[2] + (int)pa[3]*pb[3];
}
#else
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#define d_shfl_16(v, src) __shfl_sync(0xffffffffu, (v), (src), 16)
#define d_shfl_xor_16(v) __shfl_xor_sync(0xffffffffu, (v), 16)
#define d_dp4a(a, b, c) __dp4a((a), (b), (c))
#endif
#include <stdint.h>

__constant__ signed char c_lut16[16];

__global__ void k_hg_speed_of_light(
    const uint8_t * __restrict__ tiles,
    const uint16_t * __restrict__ scales_fp16,
    int R, int K, int bits,
    const signed char * __restrict__ X_q,
    const float * __restrict__ X_sc,
    float * __restrict__ Y
) {
    int rg = blockIdx.x;
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r = lane & 15;
    int sub = lane >> 4;
    int nb = K >> 7;
    size_t bstride = (bits == 2) ? 512u : 1024u;

    const uint8_t *wt = tiles + (size_t)rg * nb * bstride;
    const uint16_t *wsc = scales_fp16 + (size_t)rg * nb * 16;
    int my_lut = (int)(uint8_t)c_lut16[r];
    const int lut4_pk = 0x7F26DA81;
    const int *xp = reinterpret_cast<const int *>(X_q);

    float vs = 0.0f;
    for (int b = warp_id; b < nb; b += 8) {
        const uint32_t *wb32 = reinterpret_cast<const uint32_t *>(wt + (size_t)b * bstride);
        float ws = __half2float(*reinterpret_cast<const __half *>(&wsc[b * 16 + r]));
        int acc = 0;
        if (bits == 4) {
            #pragma unroll
            for (int it = 0; it < 8; it++) {
                uint32_t pk = wb32[it * 32 + lane];
                int s = (it << 1) + sub;
                int wlo = d_shfl_16(my_lut, pk & 15) | (d_shfl_16(my_lut, (pk >> 8) & 15) << 8)
                        | (d_shfl_16(my_lut, (pk >> 16) & 15) << 16) | (d_shfl_16(my_lut, (pk >> 24) & 15) << 24);
                int whi = d_shfl_16(my_lut, (pk >> 4) & 15) | (d_shfl_16(my_lut, (pk >> 12) & 15) << 8)
                        | (d_shfl_16(my_lut, (pk >> 20) & 15) << 16) | (d_shfl_16(my_lut, (pk >> 28) & 15) << 24);
                acc = d_dp4a(wlo, xp[b * 32 + 2 * s + 0], acc);
                acc = d_dp4a(whi, xp[b * 32 + 2 * s + 1], acc);
            }
        } else {
            #pragma unroll
            for (int it = 0; it < 4; it++) {
                uint32_t pk = wb32[it * 32 + lane];
                int s = (it << 1) + sub;
                #define CRUMB(sh) (((lut4_pk >> (((pk >> (sh)) & 3) * 8)) & 255) | (((lut4_pk >> (((pk >> ((sh)+8)) & 3) * 8)) & 255) << 8) | (((lut4_pk >> (((pk >> ((sh)+16)) & 3) * 8)) & 255) << 16) | (((lut4_pk >> (((pk >> ((sh)+24)) & 3) * 8)) & 255) << 24))
                acc = d_dp4a(CRUMB(0), xp[b * 32 + 4 * s + 0], acc);
                acc = d_dp4a(CRUMB(2), xp[b * 32 + 4 * s + 1], acc);
                acc = d_dp4a(CRUMB(4), xp[b * 32 + 4 * s + 2], acc);
                acc = d_dp4a(CRUMB(6), xp[b * 32 + 4 * s + 3], acc);
                #undef CRUMB
            }
        }
        int sum32 = acc + d_shfl_xor_16(acc);
        if (sub == 0) vs += (float)sum32 * (ws * X_sc[b]);
    }
    __shared__ float sm[8][16];
    if (sub == 0) sm[warp_id][r] = vs;
    __syncthreads();
    if (warp_id == 0 && sub == 0) {
        Y[rg * 16 + r] = (sm[0][r] + sm[1][r] + sm[2][r] + sm[3][r]) + (sm[4][r] + sm[5][r] + sm[6][r] + sm[7][r]);
    }
}

extern "C" float bench_pure_vram_us(int R, int K, int bits, int iters) {
    static const signed char lut[16] = {-127,-96,-75,-58,-44,-31,-18,-6,6,18,31,44,58,75,96,127};
    cudaMemcpyToSymbol(c_lut16, lut, 16);
    int nb = K >> 7;
    size_t bstride = (bits == 2) ? 512u : 1024u;
    size_t tb = (size_t)(R >> 4) * nb * bstride;
    size_t sb = (size_t)R * nb * 2u;
    uint8_t *dt; uint16_t *ds; signed char *dx; float *dsc, *dy;
    cudaMalloc(&dt, tb); cudaMalloc(&ds, sb); cudaMalloc(&dx, K); cudaMalloc(&dsc, nb * 4); cudaMalloc(&dy, R * 4);
    for (int w = 0; w < 10; w++) k_hg_speed_of_light<<<R >> 4, 256>>>(dt, ds, R, K, bits, dx, dsc, dy);
    cudaDeviceSynchronize();
    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
    cudaEventRecord(e0);
    for (int i = 0; i < iters; i++) k_hg_speed_of_light<<<R >> 4, 256>>>(dt, ds, R, K, bits, dx, dsc, dy);
    cudaEventRecord(e1); cudaEventSynchronize(e1);
    float ms = 0.0f; cudaEventElapsedTime(&ms, e0, e1);
    cudaFree(dt); cudaFree(ds); cudaFree(dx); cudaFree(dsc); cudaFree(dy);
    return (ms * 1000.0f) / (float)iters;
}
"""


def main() -> None:
    with tempfile.TemporaryDirectory() as td:
        cu_p = Path(td) / "sol.cu"
        so_p = Path(td) / "libsol.so"
        cu_p.write_text(KERNEL_SRC, encoding="utf-8")
        if shutil.which("nvcc"):
            subprocess.check_call(["nvcc", "-O3", "--use_fast_math", "-Xcompiler", "-fPIC", "-shared", str(cu_p), "-o", str(so_p)])
        elif shutil.which("hipcc"):
            subprocess.check_call(["hipcc", "-O3", "-fPIC", "-shared", "-x", "hip", str(cu_p), "-o", str(so_p)])
        else:
            raise SystemExit("Neither nvcc nor hipcc found on this runner.")
        lib = ctypes.CDLL(str(so_p))
        lib.bench_pure_vram_us.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
        lib.bench_pure_vram_us.restype = ctypes.c_float

        R, K = 7168, 7168
        for bits, name in ((4, "HG4-16R (4.125 bpw)"), (2, "HG2-16R (2.125 bpw)")):
            us = float(lib.bench_pure_vram_us(R, K, bits, 200))
            bytes_rd = (R // 16) * (K // 128) * (512 if bits == 2 else 1024) + R * (K // 128) * 2
            tb_s = (bytes_rd / (us * 1e-6)) / 1e12
            eq_bf16_tb_s = ((R * K * 2) / (us * 1e-6)) / 1e12
            print(f"{name}: {us:.2f} us | Physical VRAM Read: {tb_s:.3f} TB/s | Equivalent BF16 Throughput: {eq_bf16_tb_s:.2f} TB/s")


if __name__ == "__main__":
    main()
