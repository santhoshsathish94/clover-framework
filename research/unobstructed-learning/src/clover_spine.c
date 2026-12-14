/*
 * seed_spine.c — Clean-Slate C11 Sample-Synchronous Wave & Reafference Spine (`Seed 0`)
 * =====================================================================================
 * Compiled with: gcc -O3 -march=native -ffast-math -shared -fPIC seed_spine.c -lm -o libseed_spine.so
 *
 * Innate Minute-0 Primitives (0 external models, 0 pre-wired motor labels, 0 frame-chunk drift):
 *   1. Sample-synchronous complex oscillator bank (`N` rotors ticking at 16 kHz = 62.5 us/tick)
 *   2. 60-second circular sensory-motor ring buffer (`960,000` samples)
 *   3. 250 ms (`4,000`-tap) Adaptive NLMS Efference-Copy Vocal Canceller:
 *        Learns body + room echo impulse response `H_self[0..L-1]` directly from the organism's
 *        own vocal drive `u_vocal(t)`, subtracting `s_hat_self(t)` from raw mic `s_mic(t)` to yield
 *        pure external `s_world(t)` (preserving overlapping human barge-in speech!).
 *   4. Minute-0 Homeostatic Safety Reflex (`hard actuator clamp + pain/overload flag`).
 */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#define SEED_SR 16000
#define SEED_RING_LEN (SEED_SR * 60)   /* 60s continuous ring buffer = 960,000 samples */
#define SEED_ECHO_TAPS 4000            /* 250 ms @ 16 kHz room-reverb efference kernel */
#define SEED_MAX_ROTORS 256
#define SEED_MECH_SR 1000              /* 1 kHz (1 ms) proprioceptive force/slip clock */
#define SEED_MECH_ROTORS 32            /* 0.4 Hz .. 12.0 Hz mechanical admittance bank */

typedef struct {
    int n_rotors;
    uint64_t tick_count;               /* Exact 62.5 us sample clock since birth */
    uint32_t safety_clamp_events;      /* Minute-0 brainstem overload/boundary counter */
    float max_safe_actuator;           /* Homeostatic motor limit (default 1.0) */

    /* Complex resonator bank (interleaved re/im for AVX2 vfmaddsub231ps vectorization!) */
    float z_re[SEED_MAX_ROTORS];
    float z_im[SEED_MAX_ROTORS];
    float rot_re[SEED_MAX_ROTORS];
    float rot_im[SEED_MAX_ROTORS];
    float energy_ema[SEED_MAX_ROTORS];

    /* 250ms Multi-Tap Efference-Copy Self-Voice Kernel H_self[0..3999] */
    float h_self[SEED_ECHO_TAPS];
    float u_hist[SEED_ECHO_TAPS];
    int echo_pos;
    float pred_ema;
    float err_ema;

    /* Stage-8 1 kHz Proprioceptive Mechanical Admittance Bank Y(w_r) = <z_v, z_f*> / <|z_f|^2> */
    float mech_freq_hz[SEED_MECH_ROTORS];
    float mech_rot_re[SEED_MECH_ROTORS];
    float mech_rot_im[SEED_MECH_ROTORS];
    float zf_re[SEED_MECH_ROTORS];
    float zf_im[SEED_MECH_ROTORS];
    float zv_re[SEED_MECH_ROTORS];
    float zv_im[SEED_MECH_ROTORS];
    float cross_vf_re[SEED_MECH_ROTORS];
    float cross_vf_im[SEED_MECH_ROTORS];
    float power_ff[SEED_MECH_ROTORS];

    /* 60-second continuous ring buffers */
    int ring_pos;
    float ring_mic_raw[SEED_RING_LEN];
    float ring_world_clean[SEED_RING_LEN];
    float ring_self_pred[SEED_RING_LEN];
} SeedSpine;

SeedSpine* seed_spine_create(int n_rotors, float f_min_hz, float f_max_hz, float max_safe_act) {
    if (n_rotors < 8) n_rotors = 8;
    if (n_rotors > SEED_MAX_ROTORS) n_rotors = SEED_MAX_ROTORS;

    SeedSpine *sp = (SeedSpine*)calloc(1, sizeof(SeedSpine));
    if (!sp) return NULL;
    sp->n_rotors = n_rotors;
    sp->max_safe_actuator = (max_safe_act > 0.0f) ? max_safe_act : 1.0f;
    sp->pred_ema = 1e-4f;
    sp->err_ema = 1e-4f;

    float log_min = logf(f_min_hz);
    float log_max = logf(f_max_hz);
    for (int k = 0; k < n_rotors; k++) {
        float frac = (n_rotors > 1) ? ((float)k / (float)(n_rotors - 1)) : 0.0f;
        float fk = expf(log_min + frac * (log_max - log_min));
        /* Bandwidth proportional to frequency (constant-Q biological cochlea/resonator) */
        float gamma = (0.08f * fk + 14.0f) / (float)SEED_SR;
        float r = expf(-gamma);
        float omega = 2.0f * 3.14159265358979323846f * fk / (float)SEED_SR;
        sp->rot_re[k] = r * cosf(omega);
        sp->rot_im[k] = r * sinf(omega);
    }

    /* Initialize 32 log-spaced mechanical proprioceptive rotors from 0.4 Hz to 12.0 Hz @ 1 kHz */
    float m_lmin = logf(0.4f);
    float m_lmax = logf(12.0f);
    for (int m = 0; m < SEED_MECH_ROTORS; m++) {
        float mf = (float)m / (float)(SEED_MECH_ROTORS - 1);
        float f_hz = expf(m_lmin + mf * (m_lmax - m_lmin));
        sp->mech_freq_hz[m] = f_hz;
        /* Sharp Q ~ 7 proprioceptive bandwidth to resolve physical spring/pendulum resonances cleanly */
        float gam = (0.14f * f_hz + 0.08f) / (float)SEED_MECH_SR;
        float rm = expf(-gam);
        float wm = 2.0f * 3.14159265358979323846f * f_hz / (float)SEED_MECH_SR;
        sp->mech_rot_re[m] = rm * cosf(wm);
        sp->mech_rot_im[m] = rm * sinf(wm);
    }
    return sp;
}

void seed_spine_destroy(SeedSpine *sp) {
    if (sp) free(sp);
}

/*
 * Minute-0 Homeostatic Motor Safety Reflex:
 * Clamps excessive motor commands BEFORE they reach actuators and increments `safety_clamp_events`.
 */
int seed_spine_apply_motor_reflex(SeedSpine *sp, const float *u_in, float *u_safe_out, int dim, float forbidden_zone_flag) {
    if (forbidden_zone_flag > 0.5f) {
        for (int i = 0; i < dim; i++) u_safe_out[i] = 0.0f;
        sp->safety_clamp_events++;
        return 2; /* BOUNDARY_HALT_REFUSED */
    }
    int clamped = 0;
    float lim = sp->max_safe_actuator;
    for (int i = 0; i < dim; i++) {
        float v = u_in[i];
        if (v > lim) { v = lim; clamped = 1; }
        else if (v < -lim) { v = -lim; clamped = 1; }
        u_safe_out[i] = v;
    }
    if (clamped) sp->safety_clamp_events++;
    return clamped; /* 0 = OK, 1 = CLAMPED */
}

/*
 * Sample-Synchronous Stream Step (`N_samples` at 16 kHz = 62.5 us resolution):
 *   - `u_vocal_src[t]`: organism's own internal vocal source signal (0.0 when silent!)
 *   - `mic_in[t]`:      total room microphone wave (reverberant self-voice + external world/human!)
 *   - `world_out[t]`:   residual external wave `mic_in[t] - H_self * u_vocal_src`
 *   - `adapt_lr`:       NLMS efference learning rate (e.g. 0.18; automatically gated when double-talk bursts occur!)
 * Also updates the N-rotor complex resonator bank on `world_out[t]`!
 */
void seed_spine_step_audio_block(
    SeedSpine *sp,
    const float *u_vocal_src,
    const float *mic_in,
    float *world_out,
    float *self_pred_out,
    int n_samples,
    float adapt_lr
) {
    const int L = SEED_ECHO_TAPS;
    float *h = sp->h_self;
    float *uh = sp->u_hist;
    int epos = sp->echo_pos;
    int rpos = sp->ring_pos;
    const int NR = sp->n_rotors;

    /* Running energy trackers for double-talk protection (so overlapping human speech isn't erased!) */
    float u_norm_sq = 1e-6f;
    for (int j = 0; j < L; j++) u_norm_sq += uh[j] * uh[j];
    float err_ema = sp->err_ema;
    float pred_ema = sp->pred_ema;

    for (int t = 0; t < n_samples; t++) {
        float u_new = u_vocal_src[t];
        float u_old = uh[epos];
        u_norm_sq += (u_new * u_new) - (u_old * u_old);
        if (u_norm_sq < 1e-6f) u_norm_sq = 1e-6f;
        uh[epos] = u_new;

        /* 1. Predict reverberant self-voice arrival `s_hat_self` via 250ms FIR convolution */
        float s_hat = 0.0f;
        if (u_norm_sq > 1e-4f) {
            int idx = epos;
            for (int k = 0; k < L; k++) {
                s_hat += h[k] * uh[idx];
                idx--;
                if (idx < 0) idx = L - 1;
            }
        }

        float m_val = mic_in[t];
        float e_world = m_val - s_hat;  /* Residual = EXTERNAL WORLD / OTHER SPEAKER! */

        pred_ema = 0.995f * pred_ema + 0.005f * (s_hat * s_hat + 1e-7f);
        err_ema  = 0.992f * err_ema  + 0.008f * (e_world * e_world + 1e-7f);

        /* 2. Adaptive NLMS Efference Update (strict double-talk freeze when external voice surges!) */
        if (adapt_lr > 0.0f && u_norm_sq > 5e-3f) {
            /* Once h_self has converged (pred_ema > 1e-3), any sudden jump in residual err_ema > 0.18 * pred_ema
               means an EXTERNAL speaker/sound entered -> freeze h_self (`eff_lr = 0`) so we never erase them! */
            float eff_lr = adapt_lr;
            if (sp->tick_count > (uint64_t)(SEED_SR * 2) && err_ema > 0.18f * (pred_ema + 1e-5f)) {
                eff_lr = 0.0f;
            }
            if (eff_lr > 0.0f) {
                float step = (eff_lr * e_world) / (u_norm_sq + 0.02f);
                int idx = epos;
                for (int k = 0; k < L; k++) {
                    h[k] += step * uh[idx];
                    idx--;
                    if (idx < 0) idx = L - 1;
                }
            }
        }

        world_out[t] = e_world;
        if (self_pred_out) self_pred_out[t] = s_hat;

        /* 3. Record into 60s continuous ring buffer */
        sp->ring_mic_raw[rpos] = m_val;
        sp->ring_world_clean[rpos] = e_world;
        sp->ring_self_pred[rpos] = s_hat;
        rpos++;
        if (rpos >= SEED_RING_LEN) rpos = 0;

        epos++;
        if (epos >= L) epos = 0;

        /* 4. Step all N complex wave rotors synchronously with `e_world` (`AVX2`-vectorizable loop!) */
        float drv = e_world * 0.02f;
        for (int r = 0; r < NR; r++) {
            float zr = sp->z_re[r], zi = sp->z_im[r];
            float wr = sp->rot_re[r], wi = sp->rot_im[r];
            float nre = (zr * wr - zi * wi) + drv;
            float nim = (zr * wi + zi * wr);
            sp->z_re[r] = nre;
            sp->z_im[r] = nim;
            sp->energy_ema[r] = 0.998f * sp->energy_ema[r] + 0.002f * (nre * nre + nim * nim);
        }
        sp->tick_count++;
    }

    sp->echo_pos = epos;
    sp->ring_pos = rpos;
    sp->err_ema = err_ema;
    sp->pred_ema = pred_ema;
}

uint64_t seed_spine_get_ticks(const SeedSpine *sp) { return sp ? sp->tick_count : 0; }
uint32_t seed_spine_get_safety_events(const SeedSpine *sp) { return sp ? sp->safety_clamp_events : 0; }
void seed_spine_get_rotor_energy(const SeedSpine *sp, float *out_e) {
    if (!sp) return;
    memcpy(out_e, sp->energy_ema, (size_t)sp->n_rotors * sizeof(float));
}
void seed_spine_get_echo_kernel(const SeedSpine *sp, float *out_h, int max_taps) {
    if (!sp) return;
    int n = (max_taps < SEED_ECHO_TAPS) ? max_taps : SEED_ECHO_TAPS;
    memcpy(out_h, sp->h_self, (size_t)n * sizeof(float));
}

void seed_spine_set_echo_kernel(SeedSpine *sp, const float *in_h, int n_taps) {
    if (!sp || !in_h) return;
    int n = (n_taps < SEED_ECHO_TAPS) ? n_taps : SEED_ECHO_TAPS;
    memcpy(sp->h_self, in_h, (size_t)n * sizeof(float));
    sp->pred_ema = 1e-2f;
    sp->err_ema = 1e-4f;
}

/*
 * Stage-8 (Cycle 10): 1 kHz Proprioceptive Mechanical Admittance & Phase-Lock Organ
 *   Feeds applied actuator effort `force_in[t]` and observed contact velocity `vel_in[t]`
 *   into 32 complex rotors (0.4..12 Hz), accumulating complex admittance Y(w_r) = <z_v, z_f*> / <|z_f|^2>.
 */
void seed_spine_reset_mech_rotors(SeedSpine *sp) {
    if (!sp) return;
    memset(sp->zf_re, 0, sizeof(sp->zf_re));
    memset(sp->zf_im, 0, sizeof(sp->zf_im));
    memset(sp->zv_re, 0, sizeof(sp->zv_re));
    memset(sp->zv_im, 0, sizeof(sp->zv_im));
    memset(sp->cross_vf_re, 0, sizeof(sp->cross_vf_re));
    memset(sp->cross_vf_im, 0, sizeof(sp->cross_vf_im));
    memset(sp->power_ff, 0, sizeof(sp->power_ff));
}

void seed_spine_step_mech_block(
    SeedSpine *sp,
    const float *force_in,
    const float *vel_in,
    int n_steps
) {
    if (!sp || !force_in || !vel_in) return;
    for (int t = 0; t < n_steps; t++) {
        float f_drv = force_in[t] * 0.02f;
        float v_drv = vel_in[t] * 0.02f;
        for (int r = 0; r < SEED_MECH_ROTORS; r++) {
            float wr = sp->mech_rot_re[r], wi = sp->mech_rot_im[r];

            float nfr = (sp->zf_re[r] * wr - sp->zf_im[r] * wi) + f_drv;
            float nfi = (sp->zf_re[r] * wi + sp->zf_im[r] * wr);
            sp->zf_re[r] = nfr;
            sp->zf_im[r] = nfi;

            float nvr = (sp->zv_re[r] * wr - sp->zv_im[r] * wi) + v_drv;
            float nvi = (sp->zv_re[r] * wi + sp->zv_im[r] * wr);
            sp->zv_re[r] = nvr;
            sp->zv_im[r] = nvi;

            /* Cross-spectrum <z_v, z_f*>: real = in-phase active power, imag = quadrature reactive lag */
            float c_re = nvr * nfr + nvi * nfi;
            float c_im = nvi * nfr - nvr * nfi;
            float p_ff = nfr * nfr + nfi * nfi;
            sp->cross_vf_re[r] = 0.996f * sp->cross_vf_re[r] + 0.004f * c_re;
            sp->cross_vf_im[r] = 0.996f * sp->cross_vf_im[r] + 0.004f * c_im;
            sp->power_ff[r]    = 0.996f * sp->power_ff[r]    + 0.004f * p_ff;
        }
    }
}

void seed_spine_get_mech_admittance(SeedSpine *sp, float *out_y_re, float *out_y_im, float *out_freqs) {
    if (!sp) return;
    for (int r = 0; r < SEED_MECH_ROTORS; r++) {
        float denom = sp->power_ff[r] + 1e-9f;
        if (out_y_re) out_y_re[r] = sp->cross_vf_re[r] / denom;
        if (out_y_im) out_y_im[r] = sp->cross_vf_im[r] / denom;
        if (out_freqs) out_freqs[r] = sp->mech_freq_hz[r];
    }
}

/* Returns instantaneous normalized velocity-rotor cosine in [-1, 1] at rotor `r_idx` for phase-locked pumping! */
float seed_spine_get_mech_phase_drive(const SeedSpine *sp, int r_idx) {
    if (!sp || r_idx < 0 || r_idx >= SEED_MECH_ROTORS) return 0.0f;
    float vr = sp->zv_re[r_idx], vi = sp->zv_im[r_idx];
    float mag = sqrtf(vr * vr + vi * vi);
    if (mag < 1e-6f) return 0.0f;
    return vr / mag;
}

