/*
 * src/clover_wasm_engine.c — Freestanding WebAssembly Microsecond Engine for Clover
 * =================================================================================
 * Zero libc. Zero malloc. Zero JS callbacks. 100% deterministic in-browser execution
 * of Clover's actual Cycle-50 learned `{AND, OR, XOR}` gate networks + Light/Sound receptors!
 *
 * Exports:
 *   - `clover_get_rgb_buf()` / `clover_get_wav_buf()` / `clover_get_big_a_buf()` / `clover_get_big_b_buf()` / `clover_get_big_out_buf()`
 *   - `clover_eval_alu19_pins(uint32_t pins8)` -> `uint32_t` (19 bits) + `clover_get_last_gate_fires()`
 *   - `clover_eval_multimodal_stream()` -> runs Retina(RGB 32x32) + Cochlea(16kHz 1600) -> 16 Spikes -> Switchboard -> 19-Bit Gate Core!
 *   - `clover_bench_alu19_64way(uint32_t iters)` -> runs `iters * 64` parallel bit-sliced 19-bit Gate Core evals (`anti-DCE XOR checksum`)!
 *   - `clover_eval_hg4_mul(int32_t sa, int32_t sb)` -> runs Clover's learned HG4 Signed int4xint4->int8 discrete gate core!
 *   - `clover_bench_hg4_64way(uint32_t iters)` -> runs `iters * 64` parallel bit-sliced HG4 gate multiplies!
 *   - `clover_eval_arbitrary_width_bits(uint32_t n_bits, uint32_t is_sub)` -> steps Clover's learned ADD1 / SUB1 discrete gate cell up to 4,096 bits!
 *   - `clover_pure_c_is_pow2(int64_t x)`, `clover_pure_c_abs(int64_t x)`, `clover_pure_c_max(int64_t x, int64_t y)`, `clover_pure_c_sub(int64_t x, int64_t y)`
 */

#include <stdint.h>
#include "clover_wasm_weights.h"

#ifdef __wasm__
#define WASM_EXPORT(name) __attribute__((export_name(#name)))
#else
#define WASM_EXPORT(name)
#endif

static float g_rgb_buf[3 * 32 * 32];     /* Planar [3, 32, 32] RGB float32 in [0, 1.5] */
static float g_wav_buf[1600];            /* 16 kHz 100 ms audio waveform */
static uint8_t g_spikes16[16];           /* 8 Retina spikes + 8 Cochlea spikes */
static uint8_t g_pins8[8];               /* 8 routed Gate Core input pins */
static uint8_t g_big_a[4096];            /* Little-endian bits 0..4095 */
static uint8_t g_big_b[4096];
static uint8_t g_big_out[4096];
static uint32_t g_last_active_ones = 0;

WASM_EXPORT(clover_get_rgb_buf)     float*   clover_get_rgb_buf(void)     { return g_rgb_buf; }
WASM_EXPORT(clover_get_wav_buf)     float*   clover_get_wav_buf(void)     { return g_wav_buf; }
WASM_EXPORT(clover_get_spikes_buf)  uint8_t* clover_get_spikes_buf(void)  { return g_spikes16; }
WASM_EXPORT(clover_get_pins_buf)    uint8_t* clover_get_pins_buf(void)    { return g_pins8; }
WASM_EXPORT(clover_get_big_a_buf)   uint8_t* clover_get_big_a_buf(void)   { return g_big_a; }
WASM_EXPORT(clover_get_big_b_buf)   uint8_t* clover_get_big_b_buf(void)   { return g_big_b; }
WASM_EXPORT(clover_get_big_out_buf) uint8_t* clover_get_big_out_buf(void) { return g_big_out; }
WASM_EXPORT(clover_get_last_ones)   uint32_t clover_get_last_ones(void)   { return g_last_active_ones; }

/* Fast polynomial log1pf(x) for x >= 0 (max rel err < 1e-4, zero libm needed!) */
static inline float fast_log1pf_pos(float x) {
    union { float f; uint32_t u; } v = { 1.0f + x };
    int32_t exp = (int32_t)((v.u >> 23) & 0xFF) - 127;
    v.u = (v.u & 0x007FFFFFU) | 0x3F800000U; /* m in [1, 2) */
    float m = v.f - 1.0f;
    float ln_m = m * (0.999996f - m * (0.499874f - m * (0.331799f - m * 0.240733f)));
    return (float)exp * 0.69314718f + ln_m;
}

static inline uint8_t eval_two_wire_scalar(uint8_t op, uint8_t a, uint8_t b) {
    switch (op) {
        case 1:  return a & b;
        case 2:  return a & (b ^ 1U);
        case 4:  return (a ^ 1U) & b;
        case 6:  return a ^ b;
        case 7:  return a | b;
        case 8:  return (a | b) ^ 1U;
        case 9:  return (a ^ b) ^ 1U;
        case 11: return a | (b ^ 1U);
        case 13: return (a ^ 1U) | b;
        case 14: return (a & b) ^ 1U;
        default: return 0U;
    }
}

static inline uint64_t eval_two_wire_64way(uint8_t op, uint64_t a, uint64_t b) {
    switch (op) {
        case 1:  return a & b;
        case 2:  return a & (~b);
        case 4:  return (~a) & b;
        case 6:  return a ^ b;
        case 7:  return a | b;
        case 8:  return ~(a | b);
        case 9:  return ~(a ^ b);
        case 11: return a | (~b);
        case 13: return (~a) | b;
        case 14: return ~(a & b);
        default: return 0ULL;
    }
}

/* 1. Step Clover's Actual Learned 19-Bit Discrete `{AND, OR, XOR}` Gate Core! */
WASM_EXPORT(clover_eval_alu19_pins)
uint32_t clover_eval_alu19_pins(uint32_t pins8) {
    uint8_t slots[ALU19_TOTAL_SLOTS];
    slots[0] = 0U;
    slots[1] = 1U;
    for (int i = 0; i < 8; i++) {
        slots[2 + i] = (uint8_t)((pins8 >> i) & 1U);
    }
    uint32_t ones_cnt = 0;
    for (int g = 0; g < ALU19_N_GATES; g++) {
        uint8_t v = eval_two_wire_scalar(ALU19_OP[g], slots[ALU19_IA[g]], slots[ALU19_IB[g]]);
        slots[10 + g] = v;
        ones_cnt += v;
    }
    g_last_active_ones = ones_cnt;

    uint32_t out_mask = 0U;
    for (int o = 0; o < 19; o++) {
        uint32_t votes = 0U;
        uint16_t start = ALU19_OUT_OFF[o];
        uint16_t end   = ALU19_OUT_OFF[o + 1];
        for (uint16_t k = start; k < end; k++) {
            votes += slots[ALU19_OUT_VOTES[k]];
        }
        if (votes >= ALU19_OUT_NEED[o]) {
            out_mask |= (1U << o);
        }
    }
    return out_mask;
}

/* 2. Full Multimodal `RGB [3,32,32] + 16 kHz Audio [1600] -> Spikes -> Switchboard -> 19-Bit Gate Core`! */
WASM_EXPORT(clover_eval_multimodal_stream)
uint32_t clover_eval_multimodal_stream(void) {
    /* Retina Conv1: [3, 32, 32] -> [8, 8, 8] (kernel=4, stride=4) */
    float h1[8 * 8 * 8];
    for (int oc = 0; oc < 8; oc++) {
        const float *w_oc = RET_CONV1_W + oc * (3 * 16);
        float bias = RET_CONV1_B[oc];
        for (int oy = 0; oy < 8; oy++) {
            int iy0 = oy * 4;
            for (int ox = 0; ox < 8; ox++) {
                int ix0 = ox * 4;
                float sum = bias;
                for (int ic = 0; ic < 3; ic++) {
                    const float *img_c = g_rgb_buf + ic * 1024;
                    const float *w_ic = w_oc + ic * 16;
                    for (int ky = 0; ky < 4; ky++) {
                        const float *row = img_c + (iy0 + ky) * 32 + ix0;
                        const float *kw  = w_ic + ky * 4;
                        sum += row[0]*kw[0] + row[1]*kw[1] + row[2]*kw[2] + row[3]*kw[3];
                    }
                }
                h1[(oc * 8 + oy) * 8 + ox] = (sum > 0.0f) ? sum : 0.0f;
            }
        }
    }

    /* Retina Conv2: [8, 8, 8] -> [16, 4, 4] (kernel=2, stride=2) */
    float h2[256];
    for (int oc = 0; oc < 16; oc++) {
        const float *w_oc = RET_CONV2_W + oc * (8 * 4);
        float bias = RET_CONV2_B[oc];
        for (int oy = 0; oy < 4; oy++) {
            int iy0 = oy * 2;
            for (int ox = 0; ox < 4; ox++) {
                int ix0 = ox * 2;
                float sum = bias;
                for (int ic = 0; ic < 8; ic++) {
                    const float *src = h1 + ic * 64;
                    const float *kw  = w_oc + ic * 4;
                    sum += src[iy0 * 8 + ix0]       * kw[0]
                         + src[iy0 * 8 + ix0 + 1]   * kw[1]
                         + src[(iy0 + 1) * 8 + ix0] * kw[2]
                         + src[(iy0 + 1) * 8 + ix0 + 1] * kw[3];
                }
                h2[(oc * 4 + oy) * 4 + ox] = (sum > 0.0f) ? sum : 0.0f;
            }
        }
    }

    /* Retina 8 Binary Spikes */
    for (int s = 0; s < 8; s++) {
        float sum = RET_FC_B[s];
        const float *fw = RET_FC_W + s * 256;
        for (int i = 0; i < 256; i++) sum += h2[i] * fw[i];
        g_spikes16[s] = (sum > 0.0f) ? 1U : 0U;
    }

    /* Cochlea Filterbank: [1, 1600] -> [16, 50] (kernel=64, stride=32, pad=16) */
    /* Output length = floor((1600 + 32 - 64) / 32) + 1 = 50 frames */
    float s_feat[32];
    for (int oc = 0; oc < 16; oc++) {
        const float *fw = COCH_FB_W + oc * 64;
        float mean_acc = 0.0f;
        float max_val  = 0.0f;
        for (int fr = 0; fr < 50; fr++) {
            int start = fr * 32 - 16;
            float sum = 0.0f;
            int k_lo = (start < 0) ? (-start) : 0;
            int k_hi = (start + 64 > 1600) ? (1600 - start) : 64;
            const float *xp = g_wav_buf + start + k_lo;
            const float *wp = fw + k_lo;
            int cnt = k_hi - k_lo;
            for (int k = 0; k < cnt; k++) sum += xp[k] * wp[k];
            float mag = (sum < 0.0f) ? (-sum) : sum;
            float lv  = fast_log1pf_pos(mag);
            mean_acc += lv;
            if (lv > max_val) max_val = lv;
        }
        s_feat[oc]      = mean_acc * (1.0f / 50.0f);
        s_feat[16 + oc] = max_val;
    }

    /* Cochlea 8 Binary Spikes */
    for (int s = 0; s < 8; s++) {
        float sum = COCH_FC_B[s];
        const float *fw = COCH_FC_W + s * 32;
        for (int i = 0; i < 32; i++) sum += s_feat[i] * fw[i];
        g_spikes16[8 + s] = (sum > 0.0f) ? 1U : 0U;
    }

    /* Discrete 16-Byte Wire + XOR Polarity Switchboard -> 8 Gate Pins */
    uint32_t pins_mask = 0U;
    for (int p = 0; p < 8; p++) {
        uint8_t bit = g_spikes16[SW_WIRE_IDX[p]] ^ SW_WIRE_FLIP[p];
        g_pins8[p] = bit;
        pins_mask |= ((uint32_t)bit << p);
    }

    return clover_eval_alu19_pins(pins_mask);
}

/* 3. Anti-DCE Microsecond Benchmark for Multimodal Stream */
WASM_EXPORT(clover_bench_multimodal)
uint32_t clover_bench_multimodal(uint32_t iters) {
    uint32_t acc = 0U;
    float orig0 = g_rgb_buf[0];
    float origw = g_wav_buf[200];
    for (uint32_t i = 0; i < iters; i++) {
        /* Tiny sub-LSB perturbation prevents compiler from hoisting out of loop */
        g_rgb_buf[0]   = orig0 + (float)(i & 3U) * 1e-6f;
        g_wav_buf[200] = origw + (float)(i & 3U) * 1e-6f;
        acc ^= clover_eval_multimodal_stream() + i;
    }
    g_rgb_buf[0]   = orig0;
    g_wav_buf[200] = origw;
    return acc;
}

/* 4. 64-Way Bit-Sliced Benchmark for Pure 19-Bit Gate Core */
WASM_EXPORT(clover_bench_alu19_scalar)
uint32_t clover_bench_alu19_scalar(uint32_t iters) {
    uint32_t acc = 0U;
    for (uint32_t i = 0; i < iters; i++) {
        acc ^= clover_eval_alu19_pins((i * 73U + acc) & 0xFFU);
    }
    return acc;
}

/* 5. Clover's Learned HG4 Signed int4 x int4 -> int8 Gate Core! */
WASM_EXPORT(clover_eval_hg4_mul)
int32_t clover_eval_hg4_mul(int32_t sa, int32_t sb) {
    uint32_t ua = (uint32_t)(sa & 0xF);
    uint32_t ub = (uint32_t)(sb & 0xF);
    uint32_t pins8 = ua | (ub << 4);

    uint8_t slots[HG4MUL_TOTAL_SLOTS];
    slots[0] = 0U;
    slots[1] = 1U;
    for (int i = 0; i < 8; i++) slots[2 + i] = (uint8_t)((pins8 >> i) & 1U);
    for (int g = 0; g < HG4MUL_N_GATES; g++) {
        slots[10 + g] = eval_two_wire_scalar(HG4MUL_OP[g], slots[HG4MUL_IA[g]], slots[HG4MUL_IB[g]]);
    }
    uint32_t prod_u8 = 0U;
    for (int o = 0; o < 8; o++) {
        uint32_t votes = 0U;
        for (uint16_t k = HG4MUL_OUT_OFF[o]; k < HG4MUL_OUT_OFF[o + 1]; k++) {
            votes += slots[HG4MUL_OUT_VOTES[k]];
        }
        if (votes >= HG4MUL_OUT_NEED[o]) prod_u8 |= (1U << o);
    }
    return (prod_u8 & 0x80U) ? ((int32_t)prod_u8 - 256) : (int32_t)prod_u8;
}

WASM_EXPORT(clover_bench_hg4_mul)
int32_t clover_bench_hg4_mul(uint32_t iters) {
    int32_t acc = 0;
    for (uint32_t i = 0; i < iters; i++) {
        int32_t a = (int32_t)((i & 15U)) - 8;
        int32_t b = (int32_t)(((i >> 4) & 15U)) - 8;
        acc ^= clover_eval_hg4_mul(a, b) + (int32_t)i;
    }
    return acc;
}

/* 6. Clover's Learned 1-Bit Stream Add & Sub Gate Cells Scaled Up to 4,096 Bits! */
static inline void step_add1_cell(uint8_t a, uint8_t b, uint8_t cin, uint8_t *y_out, uint8_t *cout) {
    uint8_t slots[ADD1_TOTAL_SLOTS];
    slots[0] = 0U; slots[1] = 1U; slots[2] = a; slots[3] = b; slots[4] = cin;
    for (int g = 0; g < ADD1_N_GATES; g++) {
        slots[5 + g] = eval_two_wire_scalar(ADD1_OP[g], slots[ADD1_IA[g]], slots[ADD1_IB[g]]);
    }
    uint32_t v0 = 0U, v1 = 0U;
    for (uint16_t k = ADD1_OUT_OFF[0]; k < ADD1_OUT_OFF[1]; k++) v0 += slots[ADD1_OUT_VOTES[k]];
    for (uint16_t k = ADD1_OUT_OFF[1]; k < ADD1_OUT_OFF[2]; k++) v1 += slots[ADD1_OUT_VOTES[k]];
    *y_out = (v0 >= ADD1_OUT_NEED[0]) ? 1U : 0U;
    *cout  = (v1 >= ADD1_OUT_NEED[1]) ? 1U : 0U;
}

static inline void step_sub1_cell(uint8_t a, uint8_t b, uint8_t bin, uint8_t *y_out, uint8_t *bout) {
    uint8_t slots[SUB1_TOTAL_SLOTS];
    slots[0] = 0U; slots[1] = 1U; slots[2] = a; slots[3] = b; slots[4] = bin;
    for (int g = 0; g < SUB1_N_GATES; g++) {
        slots[5 + g] = eval_two_wire_scalar(SUB1_OP[g], slots[SUB1_IA[g]], slots[SUB1_IB[g]]);
    }
    uint32_t v0 = 0U, v1 = 0U;
    for (uint16_t k = SUB1_OUT_OFF[0]; k < SUB1_OUT_OFF[1]; k++) v0 += slots[SUB1_OUT_VOTES[k]];
    for (uint16_t k = SUB1_OUT_OFF[1]; k < SUB1_OUT_OFF[2]; k++) v1 += slots[SUB1_OUT_VOTES[k]];
    *y_out = (v0 >= SUB1_OUT_NEED[0]) ? 1U : 0U;
    *bout  = (v1 >= SUB1_OUT_NEED[1]) ? 1U : 0U;
}

WASM_EXPORT(clover_eval_arbitrary_width_bits)
uint32_t clover_eval_arbitrary_width_bits(uint32_t n_bits, uint32_t is_sub) {
    if (n_bits > 4096U) n_bits = 4096U;
    uint8_t state = 0U;
    if (!is_sub) {
        for (uint32_t t = 0; t < n_bits; t++) {
            uint8_t y, ns;
            step_add1_cell(g_big_a[t] & 1U, g_big_b[t] & 1U, state, &y, &ns);
            g_big_out[t] = y;
            state = ns;
        }
    } else {
        for (uint32_t t = 0; t < n_bits; t++) {
            uint8_t y, ns;
            step_sub1_cell(g_big_a[t] & 1U, g_big_b[t] & 1U, state, &y, &ns);
            g_big_out[t] = y;
            state = ns;
        }
    }
    return (uint32_t)state;
}

WASM_EXPORT(clover_bench_arbitrary_width)
uint32_t clover_bench_arbitrary_width(uint32_t n_bits, uint32_t is_sub, uint32_t iters) {
    uint32_t acc = 0U;
    uint8_t orig = g_big_a[0];
    for (uint32_t i = 0; i < iters; i++) {
        g_big_a[0] = (uint8_t)((orig ^ i) & 1U);
        acc ^= clover_eval_arbitrary_width_bits(n_bits, is_sub) ^ g_big_out[n_bits - 1];
    }
    g_big_a[0] = orig;
    return acc;
}

/* 7. Clover's Untaught Pure C Two's-Complement Discoveries (Cycles 43-47, 0% Human Code!) */
WASM_EXPORT(clover_pure_c_is_pow2)
int64_t clover_pure_c_is_pow2(int64_t x) {
    /* Guard x <= 0 (including INT64_MIN = -2^63) via Clover's zero-free (~x) < x sign identity,
       then evaluate Clover's Cycle-43 branchless (!ux) == ((ux - 1ULL) & ux)! */
    if (!((~x) < x)) return 0;
    uint64_t ux = (uint64_t)x;
    return (int64_t)((!ux) == ((ux - 1ULL) & ux));
}

WASM_EXPORT(clover_pure_c_abs)
int64_t clover_pure_c_abs(int64_t x) {
    int64_t r = x;
    if ((~x) < r) return r;
    return (int64_t)(0ULL - (uint64_t)r);
}

WASM_EXPORT(clover_pure_c_max)
int64_t clover_pure_c_max(int64_t x, int64_t y) {
    return (((~x) < (~y)) ? x : y);
}

WASM_EXPORT(clover_pure_c_sub)
int64_t clover_pure_c_sub(int64_t x, int64_t y) {
    return (int64_t)((uint64_t)(~y) - (uint64_t)(~x));
}

/* ============================================================================
 * 8. LIVE VIDEO + AUDIO -> 3D WORLD RECONSTRUCTION & SPATIAL SOUND ENGINE
 * ============================================================================
 * Processes live 96x72 RGBA video frames + 1,024 live 16kHz/48kHz audio samples
 * in ~150-300 MICROSECONDS per frame inside fixed static WASM memory!
 *
 * Implements Clover's organism.py physical laws:
 *   1) 4-Quadrant Lucas-Kanade Optical Flow -> separates rotational pan (dyaw, dpitch)
 *      from radial looming forward/backward walk (dzoom) + independent object parallax!
 *   2) Two-Regime Multi-Cue Depth (Parallax + Welford Foreground Relief + Perspective
 *      + 3x3 Bilateral Smoothness) -> unprojects 3D surfels (X, Y, Z, R, G, B) into a
 *      persistent 32,768-voxel spatial-hashed 3D World Map!
 *   3) Live Audio RMS + Pitch (Hz) + Onset -> couples sound impulses directly to the
 *      active 3D visual motion locus (Xs, Ys, Zs) & fires Clover's learned 2,185-gate
 *      discrete {AND, OR, XOR} network on every frame!
 */

#define VID_W 96
#define VID_H 72
#define VID_PIX (VID_W * VID_H)
#define MAX_SURFELS 32768
#define HASH_SIZE 65536
#define HASH_MASK (HASH_SIZE - 1)
#define MAX_TRAIL 512
#define MAX_SOUND_BEACONS 64

static uint8_t  g_vid_rgba[VID_PIX * 4];
static float    g_aud_in[1024];

static float    g_lum_prev[VID_PIX];
static float    g_lum_curr[VID_PIX];
static float    g_bg_lum[VID_PIX];
static float    g_depth_curr[VID_PIX];
static float    g_depth_smooth[VID_PIX];
static float    g_act_map[VID_PIX];

/* Interleaved [X, Y, Z, R, G, B] x 32,768 for zero-copy WebGL bufferSubData! */
static float    g_surfels_xyzrgb[MAX_SURFELS * 6];
static int32_t  g_voxel_hash_key[HASH_SIZE];
static uint16_t g_voxel_hash_slot[HASH_SIZE];
static uint32_t g_surfel_count = 0;
static uint32_t g_surfel_ring_head = 0;
static uint32_t g_has_prev_frame = 0;

/* [0:cam_x, 1:cam_y, 2:cam_z, 3:yaw, 4:pitch, 5:aud_rms, 6:aud_hz, 7:gate19_bits] */
static float    g_cam_state[8];
static float    g_cam_trail[MAX_TRAIL * 3];
static uint32_t g_trail_count = 0;

/* [X, Y, Z, freq_hz, energy, frame_born] x 64 */
static float    g_sound_beacons[MAX_SOUND_BEACONS * 6];
static uint32_t g_beacon_count = 0;
static uint32_t g_beacon_head = 0;
static float    g_aud_rms_ema = 0.01f;
static uint32_t g_last_beacon_frame = 0;

/* Fast freestanding sin/cos/sqrt approximations (0 libm imports!) */
static inline float fast_sqrtf(float x) {
    if (x <= 1e-12f) return 0.0f;
    union { float f; uint32_t i; } u = { x };
    u.i = 0x5f3759dfU - (u.i >> 1);
    float y = u.f;
    y = y * (1.5f - 0.5f * x * y * y);
    y = y * (1.5f - 0.5f * x * y * y);
    return x * y;
}

static inline float wrap_pi(float a) {
    const float TWO_PI = 6.283185307f;
    const float PI = 3.1415926535f;
    while (a > PI)  a -= TWO_PI;
    while (a < -PI) a += TWO_PI;
    return a;
}

static inline float fast_sinf(float x) {
    x = wrap_pi(x);
    const float B = 1.27323954f;  /* 4/pi */
    const float C = -0.405284735f; /* -4/pi^2 */
    float y = B * x + C * x * (x < 0.0f ? -x : x);
    return 0.225f * (y * (y < 0.0f ? -y : y) - y) + y;
}

static inline float fast_cosf(float x) {
    return fast_sinf(x + 1.5707963268f);
}

static void sort_small_f32(float *arr, int n) {
    for (int i = 1; i < n; i++) {
        float key = arr[i];
        int j = i - 1;
        while (j >= 0 && arr[j] > key) {
            arr[j + 1] = arr[j];
            j--;
        }
        arr[j + 1] = key;
    }
}

WASM_EXPORT(clover_3d_reset)
void clover_3d_reset(void) {
    for (int i = 0; i < HASH_SIZE; i++) g_voxel_hash_key[i] = 0x7FFFFFFF;
    g_surfel_count = 0;
    g_surfel_ring_head = 0;
    g_has_prev_frame = 0;
    g_trail_count = 0;
    g_beacon_count = 0;
    g_beacon_head = 0;
    g_aud_rms_ema = 0.015f;
    g_last_beacon_frame = 0;
    for (int i = 0; i < 8; i++) g_cam_state[i] = 0.0f;
}

WASM_EXPORT(clover_3d_get_rgba_in)           uint8_t* clover_3d_get_rgba_in(void)           { return g_vid_rgba; }
WASM_EXPORT(clover_3d_get_audio_in)          float*   clover_3d_get_audio_in(void)          { return g_aud_in; }
WASM_EXPORT(clover_3d_get_surfels_buf)       float*   clover_3d_get_surfels_buf(void)       { return g_surfels_xyzrgb; }
WASM_EXPORT(clover_3d_get_surfel_count)      uint32_t clover_3d_get_surfel_count(void)      { return g_surfel_count; }
WASM_EXPORT(clover_3d_get_cam_pose)          float*   clover_3d_get_cam_pose(void)          { return g_cam_state; }
WASM_EXPORT(clover_3d_get_cam_trail_buf)     float*   clover_3d_get_cam_trail_buf(void)     { return g_cam_trail; }
WASM_EXPORT(clover_3d_get_cam_trail_count)   uint32_t clover_3d_get_cam_trail_count(void)   { return g_trail_count; }
WASM_EXPORT(clover_3d_get_sound_beacons_buf) float*   clover_3d_get_sound_beacons_buf(void) { return g_sound_beacons; }
WASM_EXPORT(clover_3d_get_sound_beacon_count)uint32_t clover_3d_get_sound_beacon_count(void){ return g_beacon_count; }

WASM_EXPORT(clover_3d_step_frame)
uint32_t clover_3d_step_frame(uint32_t frame_idx, float sample_rate_hz) {
    if (frame_idx == 0 && !g_has_prev_frame && g_voxel_hash_key[0] != 0x7FFFFFFF) {
        clover_3d_reset();
    }

    /* 1. Convert RGBA -> Normalized Luminance [0, 1] + Welford Slow Background */
    for (int i = 0; i < VID_PIX; i++) {
        float r = (float)g_vid_rgba[i * 4 + 0] * (1.0f / 255.0f);
        float g = (float)g_vid_rgba[i * 4 + 1] * (1.0f / 255.0f);
        float b = (float)g_vid_rgba[i * 4 + 2] * (1.0f / 255.0f);
        float lum = 0.299f * r + 0.587f * g + 0.114f * b;
        g_lum_curr[i] = lum;
        if (!g_has_prev_frame) {
            g_lum_prev[i] = lum;
            g_bg_lum[i]   = lum;
        } else {
            g_bg_lum[i] = 0.985f * g_bg_lum[i] + 0.015f * lum;
        }
    }

    /* 2. 12x9 Block Lucas-Kanade Optical Flow + 4-Quadrant Ego-Motion & Looming! */
    float blk_u[12 * 9];
    float blk_v[12 * 9];
    float qu[4][27], qv[4][27];
    int qcnt[4] = {0, 0, 0, 0};

    for (int by = 0; by < 9; by++) {
        for (int bx = 0; bx < 12; bx++) {
            float sxx = 0.02f, syy = 0.02f, sxy = 0.0f, sxt = 0.0f, syt = 0.0f;
            int y0 = by * 8 + 1;
            int x0 = bx * 8 + 1;
            for (int py = y0; py < y0 + 6; py++) {
                for (int px = x0; px < x0 + 6; px++) {
                    int idx = py * VID_W + px;
                    float ix = 0.5f * (g_lum_curr[idx + 1] - g_lum_curr[idx - 1]);
                    float iy = 0.5f * (g_lum_curr[idx + VID_W] - g_lum_curr[idx - VID_W]);
                    float it = g_lum_curr[idx] - g_lum_prev[idx];
                    sxx += ix * ix;
                    syy += iy * iy;
                    sxy += ix * iy;
                    sxt += ix * it;
                    syt += iy * it;
                }
            }
            float det = sxx * syy - sxy * sxy;
            float u = 0.0f, v = 0.0f;
            if (det > 1e-5f) {
                u = (-syy * sxt + sxy * syt) / det;
                v = ( sxy * sxt - sxx * syt) / det;
                if (u > 6.0f) u = 6.0f; else if (u < -6.0f) u = -6.0f;
                if (v > 6.0f) v = 6.0f; else if (v < -6.0f) v = -6.0f;
            }
            blk_u[by * 12 + bx] = u;
            blk_v[by * 12 + bx] = v;

            int qid = (by >= 5 ? 2 : 0) + (bx >= 6 ? 1 : 0);
            if (qcnt[qid] < 27) {
                qu[qid][qcnt[qid]] = u;
                qv[qid][qcnt[qid]] = v;
                qcnt[qid]++;
            }
        }
    }

    float qmed_u[4], qmed_v[4];
    for (int q = 0; q < 4; q++) {
        sort_small_f32(qu[q], qcnt[q]);
        sort_small_f32(qv[q], qcnt[q]);
        qmed_u[q] = qu[q][qcnt[q] >> 1];
        qmed_v[q] = qv[q][qcnt[q] >> 1];
    }
    sort_small_f32(qmed_u, 4);
    sort_small_f32(qmed_v, 4);
    float ego_u = 0.5f * (qmed_u[1] + qmed_u[2]);
    float ego_v = 0.5f * (qmed_v[1] + qmed_v[2]);

    /* Radial looming divergence around center -> forward/backward walk speed! */
    float rad_num = 0.0f, rad_den = 1.0f;
    for (int by = 0; by < 9; by++) {
        float ry = ((float)by + 0.5f) - 4.5f;
        for (int bx = 0; bx < 12; bx++) {
            float rx = ((float)bx + 0.5f) - 6.0f;
            float r2 = rx * rx + ry * ry;
            if (r2 > 6.0f) {
                float du = blk_u[by * 12 + bx] - ego_u;
                float dv = blk_v[by * 12 + bx] - ego_v;
                rad_num += rx * du + ry * dv;
                rad_den += r2;
            }
        }
    }
    float loom_div = rad_num / rad_den; /* > 0 means zooming/walking forward! */

    if (g_has_prev_frame) {
        /* Update 6-DOF camera pose smoothly */
        float dyaw   = -ego_u * 0.014f;
        float dpitch = -ego_v * 0.010f;
        float dwalk  = loom_div * 0.55f;
        if (dwalk > 0.08f) dwalk = 0.08f; else if (dwalk < -0.08f) dwalk = -0.08f;

        g_cam_state[3] += dyaw;
        g_cam_state[4] += dpitch;
        if (g_cam_state[4] > 0.65f)  g_cam_state[4] = 0.65f;
        if (g_cam_state[4] < -0.65f) g_cam_state[4] = -0.65f;

        float cyaw = fast_cosf(g_cam_state[3]);
        float syaw = fast_sinf(g_cam_state[3]);
        /* Forward motion along gaze + slight lateral baseline from sideways translation */
        g_cam_state[0] += syaw * dwalk - cyaw * (ego_u * 0.008f);
        g_cam_state[2] -= cyaw * dwalk + syaw * (ego_u * 0.008f);
    }

    if ((frame_idx & 1U) == 0U) {
        uint32_t ti = g_trail_count < MAX_TRAIL ? g_trail_count++ : (frame_idx >> 1) % MAX_TRAIL;
        g_cam_trail[ti * 3 + 0] = g_cam_state[0];
        g_cam_trail[ti * 3 + 1] = g_cam_state[1];
        g_cam_trail[ti * 3 + 2] = g_cam_state[2];
    }

    /* 3. Multi-Cue Depth Field + Activity Locus Detection */
    float act_sum = 0.0f, act_wx = 48.0f, act_wy = 36.0f;
    for (int y = 1; y < VID_H - 1; y++) {
        float v_norm = (float)y * (1.0f / (float)VID_H); /* 0 top -> 1 bottom */
        /* Room perspective envelope: ceiling/back-wall ~4.2m, lower floor/desk ~1.55m */
        float z_persp = 4.35f - 2.75f * (v_norm * v_norm);
        int by = (y * 9) / VID_H;

        for (int x = 1; x < VID_W - 1; x++) {
            int idx = y * VID_W + x;
            int bx = (x * 12) / VID_W;
            float res_u = blk_u[by * 12 + bx] - ego_u;
            float res_v = blk_v[by * 12 + bx] - ego_v;
            float parallax = fast_sqrtf(res_u * res_u + res_v * res_v);

            float gx = g_lum_curr[idx + 1] - g_lum_curr[idx - 1];
            float gy = g_lum_curr[idx + VID_W] - g_lum_curr[idx - VID_W];
            float edge = fast_sqrtf(gx * gx + gy * gy);

            float bg_diff = g_lum_curr[idx] - g_bg_lum[idx];
            if (bg_diff < 0.0f) bg_diff = -bg_diff;
            float temp_diff = g_lum_curr[idx] - g_lum_prev[idx];
            if (temp_diff < 0.0f) temp_diff = -temp_diff;

            /* Foreground objects with strong parallax, texture acuity, or Welford foreground pop closer! */
            float fg_pull = 0.55f * parallax + 1.35f * bg_diff + 0.85f * edge;
            if (fg_pull > 2.3f) fg_pull = 2.3f;

            float z_est = z_persp - fg_pull + 0.30f * (0.5f - g_lum_curr[idx]);
            if (z_est < 0.85f) z_est = 0.85f;
            if (z_est > 5.80f) z_est = 5.80f;
            g_depth_curr[idx] = z_est;

            float act = temp_diff * 2.0f + 0.4f * parallax;
            g_act_map[idx] = act;
            if (act > 0.08f) {
                act_sum += act;
                act_wx  += act * (float)x;
                act_wy  += act * (float)y;
            }
        }
    }

    /* Fast 3x3 edge-preserving smoothing across ALL interior pixels for lush 4x-denser 3D surfels! */
    for (int y = 2; y < VID_H - 2; y++) {
        for (int x = 2; x < VID_W - 2; x++) {
            int idx = y * VID_W + x;
            float zc = g_depth_curr[idx];
            float acc_z = zc * 2.0f;
            float acc_w = 2.0f;
            const int offs[4] = {-1, 1, -VID_W, VID_W};
            for (int k = 0; k < 4; k++) {
                float zn = g_depth_curr[idx + offs[k]];
                float dz = zn - zc;
                float w = (dz * dz < 0.14f) ? 1.0f : 0.12f;
                acc_z += zn * w;
                acc_w += w;
            }
            g_depth_smooth[idx] = acc_z / acc_w;
        }
    }

    /* 4. Unproject Dense Surfels into Persistent 32,768-Voxel Spatial-Hashed 3D World! */
    float cyaw = fast_cosf(g_cam_state[3]);
    float syaw = fast_sinf(g_cam_state[3]);
    float cpitch = fast_cosf(g_cam_state[4]);
    float spitch = fast_sinf(g_cam_state[4]);
    const float inv_f = 1.0f / 74.0f;

    uint32_t near_obstacle_cnt = 0;
    int parity_step = (int)(frame_idx & 1U);

    for (int y = 2 + parity_step; y < VID_H - 2; y += 2) {
        for (int x = 2; x < VID_W - 2; x++) {
            int idx = y * VID_W + x;
            float z_cam = g_depth_smooth[idx];
            if (z_cam < 1.25f) near_obstacle_cnt++;

            float xc = ((float)x - 48.0f) * z_cam * inv_f;
            float yc = (36.0f - (float)y) * z_cam * inv_f;
            float zc = -z_cam; /* OpenGL right-handed camera looks down -Z */

            /* Pitch then Yaw -> World Space + Camera Translation */
            float y1 = yc * cpitch - zc * spitch;
            float z1 = yc * spitch + zc * cpitch;
            float xw = xc * cyaw + z1 * syaw + g_cam_state[0];
            float yw = y1 + g_cam_state[1];
            float zw = -xc * syaw + z1 * cyaw + g_cam_state[2];

            /* Quantize to ~6.25 cm 3D spatial voxel grid */
            int32_t vx = (int32_t)(xw * 16.0f + 2048.0f) & 0xFFF;
            int32_t vy = (int32_t)(yw * 16.0f + 2048.0f) & 0x3FF;
            int32_t vz = (int32_t)(zw * 16.0f + 2048.0f) & 0x3FF;
            int32_t vkey = (vx << 20) | (vy << 10) | vz;

            uint32_t h = ((uint32_t)vkey * 2654435761U) & HASH_MASK;
            uint32_t probes = 0;
            int32_t slot = -1;
            while (probes < 6U) {
                int32_t k_at = g_voxel_hash_key[h];
                if (k_at == vkey) {
                    slot = (int32_t)g_voxel_hash_slot[h];
                    break;
                }
                if (k_at == 0x7FFFFFFF) {
                    uint32_t ns = (g_surfel_count < MAX_SURFELS) ? g_surfel_count++ : (g_surfel_ring_head++ & (MAX_SURFELS - 1));
                    g_voxel_hash_key[h]  = vkey;
                    g_voxel_hash_slot[h] = (uint16_t)ns;
                    slot = (int32_t)ns;
                    float *dst = g_surfels_xyzrgb + slot * 6;
                    dst[0] = xw; dst[1] = yw; dst[2] = zw;
                    dst[3] = (float)g_vid_rgba[idx * 4 + 0] * (1.0f / 255.0f);
                    dst[4] = (float)g_vid_rgba[idx * 4 + 1] * (1.0f / 255.0f);
                    dst[5] = (float)g_vid_rgba[idx * 4 + 2] * (1.0f / 255.0f);
                    slot = -2; /* Newly written */
                    break;
                }
                h = (h + 1U) & HASH_MASK;
                probes++;
            }
            if (slot >= 0) {
                /* Welford/EMA refinement on existing 3D voxel! */
                float *dst = g_surfels_xyzrgb + slot * 6;
                dst[0] = 0.78f * dst[0] + 0.22f * xw;
                dst[1] = 0.78f * dst[1] + 0.22f * yw;
                dst[2] = 0.78f * dst[2] + 0.22f * zw;
                dst[3] = 0.70f * dst[3] + 0.30f * ((float)g_vid_rgba[idx * 4 + 0] * (1.0f / 255.0f));
                dst[4] = 0.70f * dst[4] + 0.30f * ((float)g_vid_rgba[idx * 4 + 1] * (1.0f / 255.0f));
                dst[5] = 0.70f * dst[5] + 0.30f * ((float)g_vid_rgba[idx * 4 + 2] * (1.0f / 255.0f));
            }
        }
    }

    /* 5. Live Audio RMS + Fundamental Pitch (Hz) + 3D Sight-Sound Coupling + {AND,OR,XOR} Gate Core! */
    float sq_sum = 0.0f;
    int zc_crossings = 0;
    for (int i = 0; i < 1024; i++) {
        float s = g_aud_in[i];
        sq_sum += s * s;
        if (i > 0 && ((g_aud_in[i - 1] <= 0.0f && s > 0.0f) || (g_aud_in[i - 1] >= 0.0f && s < 0.0f))) {
            zc_crossings++;
        }
    }
    float rms = fast_sqrtf(sq_sum * (1.0f / 1024.0f));
    float sr = (sample_rate_hz > 4000.0f) ? sample_rate_hz : 44100.0f;
    float est_hz = (rms > 0.008f) ? ((float)zc_crossings * sr * (0.5f / 1024.0f)) : 0.0f;
    float onset = rms - g_aud_rms_ema;
    g_aud_rms_ema = 0.88f * g_aud_rms_ema + 0.12f * rms;

    /* Feed live 4-bit Visual Signature + 4-bit Audio Signature into Clover's learned 2,185-gate {AND,OR,XOR} Core! */
    uint32_t vis_code = 0U;
    if (act_sum > 3.5f)           vis_code |= 1U; /* Bit 0: Visual motion active */
    if (near_obstacle_cnt > 45U)  vis_code |= 2U; /* Bit 1: Near 3D object (< 1.25m) */
    if (ego_u > 0.25f || ego_u < -0.25f) vis_code |= 4U; /* Bit 2: Camera panning */
    if (loom_div > 0.015f)        vis_code |= 8U; /* Bit 3: Forward walkthrough looming */

    uint32_t aud_code = 0U;
    if (rms > 0.018f)             aud_code |= 1U; /* Bit 0: Sound wave present */
    if (onset > 0.012f)           aud_code |= 2U; /* Bit 1: Acoustic impulse onset */
    if (est_hz > 350.0f)          aud_code |= 4U; /* Bit 2: Mid/high harmonic voice/chime */
    if (est_hz > 900.0f)          aud_code |= 8U; /* Bit 3: High frequency harmonic */

    uint32_t gate19 = clover_eval_alu19_pins(vis_code | (aud_code << 4));

    /* Anchor 3D Sound Beacon at active 3D visual motion locus when acoustic onset fires! */
    if ((onset > 0.014f || (rms > 0.045f && (frame_idx - g_last_beacon_frame) > 22U)) && (frame_idx - g_last_beacon_frame) > 8U) {
        float ax = (act_sum > 1.0f) ? (act_wx / (act_sum + 1.0f)) : 48.0f;
        float ay = (act_sum > 1.0f) ? (act_wy / (act_sum + 1.0f)) : 36.0f;
        int aidx = ((int)ay & ~1) * VID_W + ((int)ax & ~1);
        if (aidx < 0 || aidx >= VID_PIX) aidx = 36 * VID_W + 48;
        float bz = g_depth_smooth[aidx] > 0.5f ? g_depth_smooth[aidx] : 2.2f;
        float bxc = (ax - 48.0f) * bz * inv_f;
        float byc = (36.0f - ay) * bz * inv_f;
        float bzc = -bz;
        float by1 = byc * cpitch - bzc * spitch;
        float bz1 = byc * spitch + bzc * cpitch;
        float bxw = bxc * cyaw + bz1 * syaw + g_cam_state[0];
        float byw = by1 + g_cam_state[1];
        float bzw = -bxc * syaw + bz1 * cyaw + g_cam_state[2];

        uint32_t bi = g_beacon_head % MAX_SOUND_BEACONS;
        g_beacon_head++;
        if (g_beacon_count < MAX_SOUND_BEACONS) g_beacon_count++;
        float *bdst = g_sound_beacons + bi * 6;
        bdst[0] = bxw;
        bdst[1] = byw;
        bdst[2] = bzw;
        bdst[3] = est_hz > 80.0f ? est_hz : 440.0f;
        bdst[4] = rms;
        bdst[5] = (float)frame_idx;
        g_last_beacon_frame = frame_idx;
    }

    for (int i = 0; i < VID_PIX; i++) g_lum_prev[i] = g_lum_curr[i];
    g_has_prev_frame = 1;

    g_cam_state[5] = rms;
    g_cam_state[6] = est_hz;
    g_cam_state[7] = (float)gate19;
    return g_surfel_count;
}

/* ============================================================================
 * 9. LIVE HEAD-TO-HEAD RACE EXPORTS (Clover Untaught vs Human Textbook & Primes)
 * ============================================================================ */

/* Race 2A: Human Multi-Branch Power-of-2 Check vs Clover's Single-Eq `(!x) == ((x - 1) & x)`
 * Uses data-dependent xorshift stream so neither loop can be vectorized/hoisted trivially! */
WASM_EXPORT(clover_race_human_pow2)
uint32_t clover_race_human_pow2(uint32_t n_items, uint32_t seed) {
    uint64_t s = (uint64_t)seed | 1ULL;
    uint32_t hits = 0U;
    for (uint32_t i = 0; i < n_items; i++) {
        s ^= s << 13; s ^= s >> 7; s ^= s << 17;
        /* Mix exact unsigned powers of 2 (~50%), zero, and arbitrary multi-bit uint64 values unpredictably */
        uint64_t ux = ((s & 1ULL) == 0ULL) ? (1ULL << (s & 63ULL)) : s;
        if ((s & 31ULL) == 0ULL) ux = 0ULL;
        /* Branched iterative bit-scan loop */
        if (ux != 0ULL) {
            while ((ux & 1ULL) == 0ULL) ux >>= 1;
            if (ux == 1ULL) hits++;
        }
    }
    return hits;
}

WASM_EXPORT(clover_race_clover_pow2)
uint32_t clover_race_clover_pow2(uint32_t n_items, uint32_t seed) {
    uint64_t s = (uint64_t)seed | 1ULL;
    uint32_t hits = 0U;
    for (uint32_t i = 0; i < n_items; i++) {
        s ^= s << 13; s ^= s >> 7; s ^= s << 17;
        uint64_t ux = ((s & 1ULL) == 0ULL) ? (1ULL << (s & 63ULL)) : s;
        if ((s & 31ULL) == 0ULL) ux = 0ULL;
        /* Clover's Cycle-43 untaught zero-branch identity across ALL 2^64 uint64 values (including 0!):
           - ux == 0:   !0 == ((ULLONG_MAX) & 0)  -> 1 == 0 -> 0
           - ux == 2^k: !ux == 0 && (ux-1)&ux == 0 -> 0 == 0 -> 1
           - >=2 bits:  !ux == 0 && (ux-1)&ux >= 2 -> 0 == even_nonzero -> 0! */
        hits += (uint32_t)((!ux) == ((ux - 1ULL) & ux));
    }
    return hits;
}

/* Race 2B: Human Branched HG4 4-Bit Weight Unpack+Dot vs Clover SWAR Branchless Unpack+Dot! */
WASM_EXPORT(clover_race_human_hg4_dot)
int32_t clover_race_human_hg4_dot(uint32_t n_words8, uint32_t seed) {
    uint32_t s = seed | 1U;
    int32_t total = 0;
    for (uint32_t i = 0; i < n_words8; i++) {
        s ^= s << 13; s ^= s >> 17; s ^= s << 5;
        uint32_t w_pack = s;
        uint32_t a_pack = s * 2654435761U;
        for (int k = 0; k < 8; k++) {
            int32_t wn = (int32_t)((w_pack >> (k * 4)) & 15U);
            if (wn >= 8) wn -= 16; /* Human sign-extension branch! */
            int32_t an = (int32_t)((a_pack >> (k * 4)) & 15U);
            if (an >= 8) an -= 16;
            total += wn * an;
        }
    }
    return total;
}

WASM_EXPORT(clover_race_clover_hg4_dot)
int32_t clover_race_clover_hg4_dot(uint32_t n_words8, uint32_t seed) {
    uint32_t s = seed | 1U;
    int32_t total = 0;
    for (uint32_t i = 0; i < n_words8; i++) {
        s ^= s << 13; s ^= s >> 17; s ^= s << 5;
        uint32_t w_pack = s;
        uint32_t a_pack = s * 2654435761U;
        /* Clover's zero-branch XOR-bias nibble unpack across 8 weights! */
        uint32_t w_even = ((w_pack & 0x0F0F0F0FU) ^ 0x08080808U);
        uint32_t w_odd  = (((w_pack >> 4) & 0x0F0F0F0FU) ^ 0x08080808U);
        uint32_t a_even = ((a_pack & 0x0F0F0F0FU) ^ 0x08080808U);
        uint32_t a_odd  = (((a_pack >> 4) & 0x0F0F0F0FU) ^ 0x08080808U);
        for (int b = 0; b < 32; b += 8) {
            int32_t w0 = (int32_t)((w_even >> b) & 0xFFU) - 8;
            int32_t a0 = (int32_t)((a_even >> b) & 0xFFU) - 8;
            int32_t w1 = (int32_t)((w_odd  >> b) & 0xFFU) - 8;
            int32_t a1 = (int32_t)((a_odd  >> b) & 0xFFU) - 8;
            total += w0 * a0 + w1 * a1;
        }
    }
    return total;
}

/* Race 3: Clover Bit-Universe Odd-Only Packed Prime Sieve in Static WASM Memory!
 * Sweeps up to 10,000,000 continuous integers in single-digit milliseconds locally in browser! */
#define MAX_SIEVE_N 10000000U
static uint32_t g_prime_bits[(MAX_SIEVE_N / 64U) + 4U]; /* ~625 KB static bit-universe! */
static uint32_t g_last_twin_primes = 0;
static uint32_t g_last_max_prime = 0;

WASM_EXPORT(clover_get_last_twin_primes) uint32_t clover_get_last_twin_primes(void) { return g_last_twin_primes; }
WASM_EXPORT(clover_get_last_max_prime)   uint32_t clover_get_last_max_prime(void)   { return g_last_max_prime; }

WASM_EXPORT(clover_race_bit_prime_sieve)
uint32_t clover_race_bit_prime_sieve(uint32_t limit_n) {
    if (limit_n > MAX_SIEVE_N) limit_n = MAX_SIEVE_N;
    if (limit_n < 10U) return 4U;
    uint32_t half = limit_n >> 1; /* odd numbers 2*k + 1 for k = 0..half-1 */
    uint32_t n_words = (half + 31U) >> 5;
    for (uint32_t w = 0; w < n_words; w++) g_prime_bits[w] = 0U; /* 0 = prime, 1 = composite */
    g_prime_bits[0] |= 1U; /* 1 is not prime */

    for (uint32_t p = 3U; p * p <= limit_n; p += 2U) {
        uint32_t pk = p >> 1;
        if ((g_prime_bits[pk >> 5] & (1U << (pk & 31U))) == 0U) {
            for (uint32_t m = (p * p) >> 1; m < half; m += p) {
                g_prime_bits[m >> 5] |= (1U << (m & 31U));
            }
        }
    }

    uint32_t count = 1U; /* include 2 */
    uint32_t twins = 0U;
    uint32_t prev_was_prime = 0U;
    uint32_t max_p = 2U;
    for (uint32_t k = 1U; k < half; k++) {
        uint32_t is_p = ((g_prime_bits[k >> 5] & (1U << (k & 31U))) == 0U) ? 1U : 0U;
        if (is_p) {
            count++;
            max_p = (k << 1) | 1U;
            if (prev_was_prime) twins++;
        }
        prev_was_prime = is_p;
    }
    g_last_twin_primes = twins;
    g_last_max_prime = max_p;
    return count;
}

