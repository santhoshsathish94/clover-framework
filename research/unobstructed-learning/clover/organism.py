"""
clover/organism.py — Single Permanent Self-Developing `Clover` Organism
=======================================================================
Zero external neural checkpoints. Zero `.backward()`. Zero `pickle`. Zero language crutches.
"""
from __future__ import annotations

import ctypes
import hashlib
import json
import os
from pathlib import Path
import subprocess
import numpy as np
from PIL import Image
from scipy.fft import dct
from scipy.ndimage import gaussian_filter, gaussian_filter1d, label as cc_label
from scipy.signal import medfilt
from .absorption import CloverSubspaceSnapRouter, Crystallized3DCube


def load_or_compile_clover_spine(so_path: str | None = None) -> ctypes.CDLL:
    root = Path(__file__).resolve().parent.parent
    c_src = root / "src" / "clover_spine.c"
    if not c_src.exists():
        c_src = root / "src" / "seed_spine.c"
    if so_path is None:
        so_path = str(root / "src" / "libclover_spine.so")
    if not os.path.exists(so_path) or (c_src.exists() and os.path.getmtime(c_src) > os.path.getmtime(so_path)):
        subprocess.check_call([
            "gcc", "-O3", "-march=native", "-ffast-math", "-shared", "-fPIC",
            str(c_src), "-lm", "-o", so_path
        ])
    lib = ctypes.CDLL(so_path)
    lib.seed_spine_create.argtypes = [ctypes.c_int, ctypes.c_float, ctypes.c_float, ctypes.c_float]
    lib.seed_spine_create.restype = ctypes.c_void_p
    lib.seed_spine_destroy.argtypes = [ctypes.c_void_p]
    lib.seed_spine_destroy.restype = None

    lib.seed_spine_apply_motor_reflex.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
        ctypes.c_float,
    ]
    lib.seed_spine_apply_motor_reflex.restype = ctypes.c_int

    lib.seed_spine_step_audio_block.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
        ctypes.c_float,
    ]
    lib.seed_spine_step_audio_block.restype = None

    lib.seed_spine_get_ticks.argtypes = [ctypes.c_void_p]
    lib.seed_spine_get_ticks.restype = ctypes.c_uint64
    lib.seed_spine_get_safety_events.argtypes = [ctypes.c_void_p]
    lib.seed_spine_get_safety_events.restype = ctypes.c_uint32
    lib.seed_spine_get_rotor_energy.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float)]
    lib.seed_spine_get_echo_kernel.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_int]
    lib.seed_spine_set_echo_kernel.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_int]
    lib.seed_spine_set_echo_kernel.restype = None

    # Stage-8 (Cycle 10) 1 kHz Proprioceptive Mechanical Admittance & Phase-Lock C11 exports:
    if hasattr(lib, "seed_spine_reset_mech_rotors"):
        lib.seed_spine_reset_mech_rotors.argtypes = [ctypes.c_void_p]
        lib.seed_spine_reset_mech_rotors.restype = None
        lib.seed_spine_step_mech_block.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int,
        ]
        lib.seed_spine_step_mech_block.restype = None
        lib.seed_spine_get_mech_admittance.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
        ]
        lib.seed_spine_get_mech_admittance.restype = None
        lib.seed_spine_get_mech_phase_drive.argtypes = [ctypes.c_void_p, ctypes.c_int]
        lib.seed_spine_get_mech_phase_drive.restype = ctypes.c_float
    return lib


load_or_compile_seed_spine = load_or_compile_clover_spine


class Clover:
    """Single permanent self-developing Clover organism (`Stages 0 -> 14+`, `4x RTX 3090` CUDA Forge)."""

    def __init__(self, n_motor_wires: int = 4, n_rotors: int = 96, max_safe_actuator: float = 1.0, so_path: str | None = None):
        self.lib = load_or_compile_clover_spine(so_path)
        self.n_rotors = n_rotors
        self.n_wires = n_motor_wires
        self.ptr = self.lib.seed_spine_create(n_rotors, 90.0, 6800.0, max_safe_actuator)

        # Learned body schemas (born ALL ZERO — discovered strictly through active babbling!):
        self.J_gaze = np.zeros((2, n_motor_wires), dtype=np.float32)   # u -> global (dx, dy) optical shift
        self.J_hand = np.zeros((2, n_motor_wires), dtype=np.float32)   # u -> self-hand (dx, dy) in ego-stabilized frame
        self.gaze_wire_mask = np.zeros(n_motor_wires, dtype=bool)
        self.hand_wire_mask = np.zeros(n_motor_wires, dtype=bool)
        self.self_entity_color_sig: np.ndarray | None = None

        # Stage-1 learned unlabeled 3D physics priors:
        self.learned_field_q = np.zeros(3, dtype=np.float64)
        self.learned_surfaces: list[dict] = []
        self.ref_touch_lag_sec: float = 0.0

        # Stage-2 modular 3D bilinear cavities (spawned dynamically via spectral mitosis):
        self.cavities: list[Modular3DCavity] = []
        self.active_cavity_idx: int | None = None

        # Stage-3 native 8-control vocal tract + zero-text acoustic grounding memory:
        self.vocal_organ = SeedVocalApparatus(sr=16000)
        self.acoustic_ear = SeedHarmonicProsodicEar(sr=16000)
        self.acoustic_lexicon: list[dict] = []  # Unlabeled acoustic wave clusters -> world dim bindings (`0` text strings!)

        # Stage-5 (Cycle 7) live physical-room AE/AWB/50Hz-immune Welford novelty & 3D eigenmode observer:
        self.live_room_sensor = LiveRoomWelfordSensor()

        # Stage-6 (Cycle 8) zero-text multi-object relational lexicon & 2-hop interventional tool schemas:
        self.relational_lexicon: list[dict] = []
        self.causal_tool_schemas: dict[int, dict] = {}

        # Stage-7..10 (Cycles 9..12) non-linguistic wave-field admittance, C11 mechanical impedance, & self-play memory:
        self.wave_layer_admittance: list[dict] = []   # [{color_sig: [r,g,b], gain: float, touches: int}]
        self.mech_impedance_memory: list[dict] = []   # [{sig: [...], stiction_u: float, res_idx: int, res_hz: float, peak_y_re: float}]
        self.self_play_habituation: dict[str, dict] = {}
        # Stage-12+ (Cycles 14..16): Noise-filtered absorbed 3D Weight Cubes (`SubspaceSnapRouter` from gcs_engine.py):
        self.absorbed_cube_router = CloverSubspaceSnapRouter()

    def close(self):
        if getattr(self, "ptr", None):
            self.lib.seed_spine_destroy(self.ptr)
            self.ptr = None

    def __del__(self):
        self.close()

    # ------------------------------------------------------------------
    # 1. Minute-0 Motor Safety Reflex
    # ------------------------------------------------------------------
    def safe_motor_command(self, u_raw: np.ndarray, forbidden_zone: bool = False) -> tuple[np.ndarray, str]:
        u_in = np.asarray(u_raw, dtype=np.float32)
        u_out = np.zeros_like(u_in)
        rc = self.lib.seed_spine_apply_motor_reflex(
            self.ptr,
            u_in.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            u_out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            len(u_in),
            1.0 if forbidden_zone else 0.0,
        )
        status = "OK" if rc == 0 else ("CLAMPED_TORQUE" if rc == 1 else "BOUNDARY_HALT_REFUSED")
        return u_out, status

    # ------------------------------------------------------------------
    # 2. Sample-Synchronous 16 kHz Audio + 250ms Vocal Efference Cancellation
    # ------------------------------------------------------------------
    def step_audio_wave(self, u_vocal: np.ndarray, mic_in: np.ndarray, adapt_lr: float = 0.22) -> dict:
        uv = np.ascontiguousarray(u_vocal, dtype=np.float32)
        mi = np.ascontiguousarray(mic_in, dtype=np.float32)
        n = len(mi)
        w_out = np.zeros(n, dtype=np.float32)
        s_out = np.zeros(n, dtype=np.float32)
        self.lib.seed_spine_step_audio_block(
            self.ptr,
            uv.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            mi.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            w_out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            s_out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            n,
            float(adapt_lr),
        )
        rot_e = np.zeros(self.n_rotors, dtype=np.float32)
        self.lib.seed_spine_get_rotor_energy(self.ptr, rot_e.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
        return {
            "world_audio": w_out,
            "self_echo_pred": s_out,
            "rotor_energy": rot_e,
            "ticks_62_5us": int(self.lib.seed_spine_get_ticks(self.ptr)),
        }

    # ------------------------------------------------------------------
    # 3. 2D Fourier Phase-Correlation Global Ego-Gaze Shift Estimator
    # ------------------------------------------------------------------
    @staticmethod
    def _patch_fft_shift(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
        g1 = a - np.mean(a)
        g2 = b - np.mean(b)
        H, W = g1.shape
        win = np.outer(np.hanning(H), np.hanning(W)).astype(np.float32)
        F1 = np.fft.fft2(g1 * win)
        F2 = np.fft.fft2(g2 * win)
        # Unwhitened cross-correlation weights actual pixel area/energy rather than 1-pixel edge spikes!
        corr = np.real(np.fft.ifft2(F2 * np.conj(F1)))
        iy, ix = np.unravel_index(int(np.argmax(corr)), corr.shape)
        dy = float(iy - H) if iy > H // 2 else float(iy)
        dx = float(ix - W) if ix > W // 2 else float(ix)
        return dx, dy

    @classmethod
    def estimate_global_fourier_shift(cls, frame_prev: np.ndarray, frame_curr: np.ndarray) -> tuple[float, float]:
        """
        Estimates global camera pan `(dx, dy)` via 4-Quadrant Spatial Consensus:
        A genuine camera gaze pan shifts ALL 4 quadrants of the visual field identically;
        a localized moving hand/object shifts at most 1 quadrant -> median across the 4 quadrants is 0.0!
        """
        g1 = np.mean(frame_prev.astype(np.float32), axis=-1) if frame_prev.ndim == 3 else frame_prev.astype(np.float32)
        g2 = np.mean(frame_curr.astype(np.float32), axis=-1) if frame_curr.ndim == 3 else frame_curr.astype(np.float32)
        H, W = g1.shape
        mh, mw = H // 2, W // 2
        quads = [
            (slice(0, mh), slice(0, mw)),
            (slice(0, mh), slice(mw, W)),
            (slice(mh, H), slice(0, mw)),
            (slice(mh, H), slice(mw, W)),
        ]
        dxs, dys = [], []
        for sy, sx in quads:
            dx_q, dy_q = cls._patch_fft_shift(g1[sy, sx], g2[sy, sx])
            dxs.append(dx_q)
            dys.append(dy_q)
        return float(np.median(dxs)), float(np.median(dys))

    @staticmethod
    def stabilize_frame(frame: np.ndarray, cum_dx: float, cum_dy: float) -> np.ndarray:
        """Shifts frame back by `(-cum_dx, -cum_dy)` via Fourier phase rotor `exp(i*(kx*dx + ky*dy))`!"""
        sx, sy = int(round(cum_dx)), int(round(cum_dy))
        return np.roll(np.roll(frame, shift=sy, axis=0), shift=sx, axis=1)

    @staticmethod
    def extract_wavepackets(frame_rgb: np.ndarray, bg_rgb: np.ndarray) -> list[dict]:
        """
        Segments coherent foreground wavepackets by BOTH foreground energy AND chromatic cohesion
        (preventing two touching differently-colored objects — e.g. Self-Hand touching a World Block —
        from fusing into one averaged blob!).
        """
        f_f32 = frame_rgb.astype(np.float32)
        diff = np.linalg.norm(f_f32 - bg_rgb.astype(np.float32), axis=-1)
        fg = diff > 28.0
        if int(np.sum(fg)) < 16:
            return []

        # Chromatic hue-sector split on foreground pixels (3 opponent sectors: Green-dominant, Red/Warm-dominant, Blue-dominant):
        r, g, b = f_f32[:, :, 0], f_f32[:, :, 1], f_f32[:, :, 2]
        sectors = [
            fg & (g > r + 20.0) & (g > b + 15.0),
            fg & (r > g + 20.0) & (r > b + 20.0),
            fg & (b > r + 20.0) & (b > g + 15.0),
        ]
        packets = []
        for sec_mask in sectors:
            if int(np.sum(sec_mask)) < 14:
                continue
            lbl, n_cc = cc_label(sec_mask)
            for cid in range(1, n_cc + 1):
                ys, xs = np.where(lbl == cid)
                if len(ys) < 14:
                    continue
                col = np.mean(f_f32[ys, xs], axis=0) / 255.0
                packets.append({
                    "cx": float(np.mean(xs)),
                    "cy": float(np.mean(ys)),
                    "area": len(ys),
                    "color": col,
                })
        return packets

    # ------------------------------------------------------------------
    # 4. Stage 0: Poisson Interventional `do(u)` Self-vs-World Discovery!
    # ------------------------------------------------------------------
    def discover_self_vs_world_from_babbling(
        self,
        frames_rgb: list[np.ndarray],
        motor_cmds_u: np.ndarray,
    ) -> dict:
        """
        Given ONLY raw unlabeled `frames_rgb[0..T]` and motor bursts `motor_cmds_u[0..T-1]`
        (which MUST include `do(u = 0)` catch windows alongside Poisson bursts!):
          Step 1: Factor out global camera shifts `(dx_gaze, dy_gaze)` via 2D FFT phase correlation
                  and fit interventional Gaze Jacobian `J_gaze`!
          Step 2: Stabilize frames into world-allocentric coordinates, compute temporal median
                  background, and track persistent color-coherent wavepackets across steps.
          Step 3: For each tracked entity `e` and each wire `w`:
                  Compute **Poisson Interventional Do-Score**:
                      S_do(e, w) = || E[dv_e | do(u_w > +0.3)] - E[dv_e | do(u_w < -0.3)] ||
                                   / (std(dv_e | do(u == 0)) + 0.35)
                  AND **Unconditional Consistency `P_resp(e)`**: fraction of active limb bursts
                  where entity `e` actually moved in the predicted direction!
                    * `P_resp >= 0.80` & `S_do >= 3.0` -> **`SELF` (Own Hand/Limb!)**
                    * `0.12 <= P_resp < 0.80` & moves ONLY near `SELF` -> **`WORLD_CONTACTABLE`**
                    * `P_resp < 0.12` or `S_do < 2.2` -> **`WORLD_INDEPENDENT` (even if rhythmic!)**
        """
        T = len(motor_cmds_u)
        assert len(frames_rgb) == T + 1

        # Step 1: Global Ego-Gaze Discovery via 2D Fourier Phase Correlation
        gaze_deltas = np.zeros((T, 2), dtype=np.float32)  # (-dx_img, -dy_img) = camera gaze motion
        cum_dx, cum_dy = 0.0, 0.0
        stab_frames = [frames_rgb[0]]
        for t in range(T):
            dx_im, dy_im = self.estimate_global_fourier_shift(frames_rgb[t], frames_rgb[t + 1])
            # When camera pans right (+gaze_x), room image shifts left (-dx_im)
            gaze_deltas[t] = [-dx_im, -dy_im]
            cum_dx -= dx_im
            cum_dy -= dy_im
            stab_frames.append(self.stabilize_frame(frames_rgb[t + 1], cum_dx, cum_dy))

        # Fit Gaze Jacobian ONLY on interventional contrast (`do(u_w)` vs `do(u == 0)` catch trials!):
        catch_mask = np.linalg.norm(motor_cmds_u, axis=1) < 1e-4
        gaze_noise = float(np.std(gaze_deltas[catch_mask]) + 0.25) if np.any(catch_mask) else 0.35

        J_gaze_est = np.zeros((2, self.n_wires), dtype=np.float32)
        gaze_do_scores = np.zeros(self.n_wires, dtype=np.float32)
        for w in range(self.n_wires):
            pos_m = motor_cmds_u[:, w] > 0.25
            neg_m = motor_cmds_u[:, w] < -0.25
            if np.sum(pos_m) >= 3 and np.sum(neg_m) >= 3:
                diff_g = np.mean(gaze_deltas[pos_m], axis=0) - np.mean(gaze_deltas[neg_m], axis=0)
                gaze_do_scores[w] = float(np.linalg.norm(diff_g) / gaze_noise)
                if gaze_do_scores[w] >= 3.0:
                    denom_u = float(np.mean(motor_cmds_u[pos_m, w]) - np.mean(motor_cmds_u[neg_m, w]))
                    J_gaze_est[:, w] = diff_g / max(denom_u, 1e-5)

        self.J_gaze = J_gaze_est
        self.gaze_wire_mask = gaze_do_scores >= 3.0

        # Step 2: World-Stabilized Background & Wavepacket Tracking (by color signature nearest-match)
        bg_med = np.median(np.stack(stab_frames[:: max(1, len(stab_frames) // 25)], axis=0), axis=0).astype(np.uint8)
        init_pkts = self.extract_wavepackets(stab_frames[0], bg_med)
        n_ent = len(init_pkts)
        tracks_xy = np.full((T + 1, n_ent, 2), np.nan, dtype=np.float32)
        ent_colors = [p["color"] for p in init_pkts]
        for e_i, p in enumerate(init_pkts):
            tracks_xy[0, e_i] = [p["cx"], p["cy"]]

        for t in range(1, T + 1):
            pkts = self.extract_wavepackets(stab_frames[t], bg_med)
            for e_i, c_ref in enumerate(ent_colors):
                if not pkts:
                    continue
                best_p = min(pkts, key=lambda p: float(np.linalg.norm(p["color"] - c_ref)))
                if float(np.linalg.norm(best_p["color"] - c_ref)) < 0.22:
                    tracks_xy[t, e_i] = [best_p["cx"], best_p["cy"]]

        # Step 3: Poisson Interventional `do(u)` vs `do(u = 0)` Contingency Per Entity!
        d_xy = tracks_xy[1:] - tracks_xy[:-1]  # (T, n_ent, 2)
        entities_report = []
        self_idx = None
        best_self_score = 0.0

        for e_i in range(n_ent):
            valid_t = ~np.isnan(d_xy[:, e_i, 0])
            catch_v = valid_t & catch_mask
            # Crucial: if an external pendulum/ball keeps moving during `do(u = 0)` catch windows,
            # `catch_std` is HIGH (~2.5 px), automatically crushing superstitious correlation!
            catch_std = float(np.sqrt(np.mean(np.sum(d_xy[catch_v, e_i] ** 2, axis=-1))) + 0.30) if np.any(catch_v) else 0.50

            wire_scores = np.zeros(self.n_wires, dtype=np.float32)
            J_e = np.zeros((2, self.n_wires), dtype=np.float32)
            for w in range(self.n_wires):
                if self.gaze_wire_mask[w]:
                    continue  # Already explained by global camera pan!
                pos_m = valid_t & (motor_cmds_u[:, w] > 0.25)
                neg_m = valid_t & (motor_cmds_u[:, w] < -0.25)
                if np.sum(pos_m) >= 3 and np.sum(neg_m) >= 3:
                    contrast = np.mean(d_xy[pos_m, e_i], axis=0) - np.mean(d_xy[neg_m, e_i], axis=0)
                    wire_scores[w] = float(np.linalg.norm(contrast) / catch_std)
                    if wire_scores[w] >= 2.6:
                        du = float(np.mean(motor_cmds_u[pos_m, w]) - np.mean(motor_cmds_u[neg_m, w]))
                        J_e[:, w] = contrast / max(du, 1e-5)

            max_do = float(np.max(wire_scores)) if len(wire_scores) else 0.0
            cand_wires = wire_scores >= 2.6

            # Unconditional response probability across active limb bursts:
            if np.any(cand_wires):
                u_limb_mag = np.linalg.norm(motor_cmds_u[:, cand_wires], axis=1)
                act_t = valid_t & (u_limb_mag > 0.30)
                if np.sum(act_t) >= 4:
                    pred_d = (J_e @ motor_cmds_u[act_t].T).T
                    actual_d = d_xy[act_t, e_i]
                    cos_align = np.sum(pred_d * actual_d, axis=1) / (np.linalg.norm(pred_d, axis=1) * (np.linalg.norm(actual_d, axis=1) + 0.25) + 1e-6)
                    p_uncond = float(np.mean((np.linalg.norm(actual_d, axis=1) > 0.6) & (cos_align > 0.55)))
                else:
                    p_uncond = 0.0
            else:
                p_uncond = 0.0

            if max_do >= 3.0 and p_uncond >= 0.78:
                role = "SELF_BODY"
                if max_do > best_self_score:
                    best_self_score = max_do
                    self_idx = e_i
                    self.J_hand = J_e
                    self.hand_wire_mask = cand_wires
                    self.self_entity_color_sig = ent_colors[e_i]
            else:
                role = "WORLD_INDEPENDENT"

            entities_report.append({
                "entity_idx": e_i,
                "color_rgb": np.round(ent_colors[e_i] * 255).astype(int).tolist(),
                "catch_window_spontaneous_speed_px": round(catch_std - 0.30, 3),
                "max_do_intervention_score": round(max_do, 3),
                "unconditional_response_prob": round(p_uncond, 3),
                "classification": role,
            })

        # Second pass: check if any `WORLD` entity moved contingently ONLY when `SELF_BODY` actively pushed toward it (`Contact-Conditional`)!
        if self_idx is not None:
            pred_hand_vel = (self.J_hand @ motor_cmds_u.T).T  # (T, 2)
            for e_i, rep in enumerate(entities_report):
                if e_i == self_idx:
                    continue
                rel_vec = tracks_xy[:-1, e_i] - tracks_xy[:-1, self_idx]
                dist_to_self = np.linalg.norm(rel_vec, axis=-1)
                approaching = np.sum(rel_vec * pred_hand_vel, axis=-1) > 2.0
                push_m = (dist_to_self < 16.0) & approaching & (~np.isnan(d_xy[:, e_i, 0]))
                far_m  = (dist_to_self >= 18.0) & (~np.isnan(d_xy[:, e_i, 0]))
                move_push = float(np.mean(np.linalg.norm(d_xy[push_m, e_i], axis=-1) > 0.8)) if np.sum(push_m) >= 2 else 0.0
                move_far  = float(np.mean(np.linalg.norm(d_xy[far_m, e_i], axis=-1) > 0.8)) if np.sum(far_m) >= 3 else 0.0
                if move_push >= 0.40 and move_far < 0.08:
                    rep["classification"] = "WORLD_CONTACT_PUSHABLE"
                    rep["contact_move_prob_push_vs_far"] = [round(move_push, 3), round(move_far, 3)]

        return {
            "gaze_wires_discovered": np.nonzero(self.gaze_wire_mask)[0].tolist(),
            "hand_wires_discovered": np.nonzero(self.hand_wire_mask)[0].tolist(),
            "dead_or_unclaimed_wires": np.nonzero(~(self.gaze_wire_mask | self.hand_wire_mask))[0].tolist(),
            "J_gaze": np.round(self.J_gaze, 3).tolist(),
            "J_hand": np.round(self.J_hand, 3).tolist(),
            "entities": entities_report,
        }

    # ------------------------------------------------------------------
    # Persistence Across Developmental Cycles (Never Start From Zero Twice!)
    # ------------------------------------------------------------------
    def save_state(self, path: str) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        h_buf = np.zeros(4000, dtype=np.float32)
        self.lib.seed_spine_get_echo_kernel(self.ptr, h_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), 4000)
        surf_arr = np.array(
            [[*s["p_q"], *s["n"], s["rho"], s.get("hits", 1)] for s in self.learned_surfaces],
            dtype=np.float64,
        ) if self.learned_surfaces else np.zeros((0, 8), dtype=np.float64)
        cav_json = json.dumps([c.to_dict() for c in self.cavities]).encode("utf-8")
        lex_serial = [
            {
                "cluster_id": e["cluster_id"],
                "proto_cep": e["proto_cep"].tolist(),
                "coords": [c.tolist() for c in e["coords"]],
                "bound_dim": e["bound_dim"],
                "bound_val": e["bound_val"],
            }
            for e in self.acoustic_lexicon
        ]
        lex_json = json.dumps(lex_serial).encode("utf-8")
        rel_serial = [
            {
                "rel_id": r["rel_id"],
                "proto_cep": r["proto_cep"].tolist(),
                "samples": [s.tolist() for s in r["samples"][:6]],
                "bound_dim": r["bound_dim"],
                "bound_sign": r["bound_sign"],
                "bound_thr": r["bound_thr"],
            }
            for r in self.relational_lexicon
        ]
        rel_json = json.dumps(rel_serial).encode("utf-8")
        tool_serial = {
            str(k): {
                "entity_id": int(v["entity_id"]),
                "synergy": float(v["synergy"]),
                "g11": float(v["g11"]),
                "g_null_max": float(v["g_null_max"]),
                "J_chain": v["J_chain"].tolist(),
                "demoted": bool(v.get("demoted", False)),
            }
            for k, v in self.causal_tool_schemas.items()
        }
        tool_json = json.dumps(tool_serial).encode("utf-8")
        nonling_json = json.dumps({
            "wave_layer_admittance": self.wave_layer_admittance,
            "mech_impedance_memory": self.mech_impedance_memory,
            "self_play_habituation": self.self_play_habituation,
            "absorbed_cubes": self.absorbed_cube_router.to_list(),
        }).encode("utf-8")
        tmp_path = path + ".tmp.npz"
        np.savez(
            tmp_path,
            J_gaze=self.J_gaze,
            J_hand=self.J_hand,
            gaze_wire_mask=self.gaze_wire_mask,
            hand_wire_mask=self.hand_wire_mask,
            self_color=(self.self_entity_color_sig if self.self_entity_color_sig is not None else np.array([-1.0, -1.0, -1.0], dtype=np.float32)),
            h_self=h_buf,
            learned_field_q=self.learned_field_q,
            learned_surfaces=surf_arr,
            ref_touch_lag_sec=np.array([self.ref_touch_lag_sec], dtype=np.float64),
            cavities_json_u8=np.frombuffer(cav_json, dtype=np.uint8),
            lexicon_json_u8=np.frombuffer(lex_json, dtype=np.uint8),
            relational_json_u8=np.frombuffer(rel_json, dtype=np.uint8),
            tool_schemas_json_u8=np.frombuffer(tool_json, dtype=np.uint8),
            nonling_json_u8=np.frombuffer(nonling_json, dtype=np.uint8),
            vocal_babble_X=(self.vocal_organ.babble_X if self.vocal_organ.babble_X is not None else np.zeros((0, 14), dtype=np.float32)),
            vocal_babble_U=(self.vocal_organ.babble_U if self.vocal_organ.babble_U is not None else np.zeros((0, 5), dtype=np.float32)),
            vocal_inv_W=(self.vocal_organ.inv_W if self.vocal_organ.inv_W is not None else np.zeros((0, 5), dtype=np.float32)),
        )
        os.replace(tmp_path, path)

    def load_state(self, path: str) -> None:
        d = np.load(path, allow_pickle=False)
        self.J_gaze = d["J_gaze"].astype(np.float32)
        self.J_hand = d["J_hand"].astype(np.float32)
        self.gaze_wire_mask = d["gaze_wire_mask"].astype(bool)
        self.hand_wire_mask = d["hand_wire_mask"].astype(bool)
        sc = d["self_color"].astype(np.float32)
        self.self_entity_color_sig = None if sc[0] < 0 else sc
        h_buf = np.ascontiguousarray(d["h_self"], dtype=np.float32)
        self.lib.seed_spine_set_echo_kernel(self.ptr, h_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), len(h_buf))
        if "learned_field_q" in d:
            self.learned_field_q = d["learned_field_q"].astype(np.float64)
        if "ref_touch_lag_sec" in d:
            self.ref_touch_lag_sec = float(d["ref_touch_lag_sec"][0])
        if "learned_surfaces" in d and len(d["learned_surfaces"]) > 0:
            self.learned_surfaces = [
                {"p_q": row[:3], "n": row[3:6], "rho": float(row[6]), "hits": int(row[7]), "first_frame": 0}
                for row in d["learned_surfaces"]
            ]
        if "cavities_json_u8" in d and len(d["cavities_json_u8"]) > 0:
            raw_c = json.loads(d["cavities_json_u8"].tobytes().decode("utf-8"))
            self.cavities = [Modular3DCavity.from_dict(x) for x in raw_c]
        if "lexicon_json_u8" in d and len(d["lexicon_json_u8"]) > 0:
            raw_l = json.loads(d["lexicon_json_u8"].tobytes().decode("utf-8"))
            self.acoustic_lexicon = [
                {
                    "cluster_id": e["cluster_id"],
                    "proto_cep": np.array(e["proto_cep"], dtype=np.float32),
                    "coords": [np.array(c, dtype=np.float64) for c in e["coords"]],
                    "bound_dim": e["bound_dim"],
                    "bound_val": e["bound_val"],
                }
                for e in raw_l
            ]
        if "vocal_babble_X" in d and len(d["vocal_babble_X"]) > 0:
            self.vocal_organ.babble_X = d["vocal_babble_X"].astype(np.float32)
            self.vocal_organ.babble_U = d["vocal_babble_U"].astype(np.float32)
            self.vocal_organ.inv_W = d["vocal_inv_W"].astype(np.float32)
        if "relational_json_u8" in d and len(d["relational_json_u8"]) > 0:
            raw_r = json.loads(d["relational_json_u8"].tobytes().decode("utf-8"))
            self.relational_lexicon = [
                {
                    "rel_id": r["rel_id"],
                    "proto_cep": np.array(r["proto_cep"], dtype=np.float32),
                    "samples": [np.array(s, dtype=np.float64) for s in r["samples"]],
                    "bound_dim": r["bound_dim"],
                    "bound_sign": r["bound_sign"],
                    "bound_thr": float(r["bound_thr"]),
                }
                for r in raw_r
            ]
        if "tool_schemas_json_u8" in d and len(d["tool_schemas_json_u8"]) > 0:
            raw_t = json.loads(d["tool_schemas_json_u8"].tobytes().decode("utf-8"))
            self.causal_tool_schemas = {
                int(k): {
                    "entity_id": int(v["entity_id"]),
                    "synergy": float(v["synergy"]),
                    "g11": float(v["g11"]),
                    "g_null_max": float(v["g_null_max"]),
                    "J_chain": np.array(v["J_chain"], dtype=np.float64),
                    "demoted": bool(v.get("demoted", False)),
                }
                for k, v in raw_t.items()
            }
        if "nonling_json_u8" in d and len(d["nonling_json_u8"]) > 0:
            raw_nl = json.loads(d["nonling_json_u8"].tobytes().decode("utf-8"))
            self.wave_layer_admittance = list(raw_nl.get("wave_layer_admittance", []))
            self.mech_impedance_memory = list(raw_nl.get("mech_impedance_memory", []))
            self.self_play_habituation = dict(raw_nl.get("self_play_habituation", {}))
            if "absorbed_cubes" in raw_nl:
                self.absorbed_cube_router = CloverSubspaceSnapRouter.from_list(raw_nl["absorbed_cubes"])

    # ------------------------------------------------------------------
    # 5. Stage 1 (Cycle 2): Label-Free 3D Looming, Surfaces, Blackout & Sight+Sound!
    # ------------------------------------------------------------------
    def observe_unlabeled_world_stream(
        self,
        frames_rgb: list[np.ndarray],
        frame_times_sec: np.ndarray,
        bg_world_ref: np.ndarray,
        motor_cmds_u: np.ndarray | None = None,
        u_vocal_16k: np.ndarray | None = None,
        mic_raw_16k: np.ndarray | None = None,
        ref_touch_lag_sec: float | None = None,
        fovea_crops_rgb: list[np.ndarray | None] | None = None,
        fovea_bg_crops_rgb: list[np.ndarray | None] | None = None,
        fovea_mag: float = 3.0,
    ) -> dict:
        """
        Observes an unlabeled 3D perspective stream with ZERO physics constants (`no 9.81, no 343, no 'floor'`)
        and ZERO `if occluded:` branches:
          1. Uses persisted Stage-0 `J_gaze` to ego-stabilize camera pan and `h_self` in C11 `SeedSpine`
             to cancel simultaneous reverberant self-babbling!
          2. Maps any non-SELF foreground wavepacket `(u, v, s)` (`s = sqrt(intensity_area / pi)`) into
             exact linear 3D looming coordinates: `q = [(u - W/2)/s, (v - H/2)/s, 1/s]`.
          3. Estimates direction-agnostic field acceleration `a_q` on smooth flight triples and solves
             Shared-Acceleration Arc Intersection at velocity-jump cusps to discover unlabeled Impulse
             Surface Loci `(p_surf, normal_n, restitution_rho)` + sub-millisecond impact instants `t_impact`!
          4. Propagates `(q_hat, v_hat)` continuously across dark/occluded frames (`alpha -> 0`), including
             bouncing off discovered surface loci in total darkness!
          5. Pairs `t_impact` with 16 kHz `world_audio` wavefront onsets: checks Looming-Acoustic invariant
             `CV(dt_aud * s_impact)` to separate genuine 3D impacts (`ACOUSTIC_COUPLED`) from random clicks!
        """
        T = len(frames_rgb)
        H, W, _ = frames_rgb[0].shape
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)

        # 1. Ego-stabilize frames using Stage-0 learned `J_gaze` (zero new babbling!)
        cum_cam = np.zeros(2, dtype=np.float32)
        obs_q = np.full((T, 3), np.nan, dtype=np.float64)
        obs_uvs = np.full((T, 3), np.nan, dtype=np.float64)
        obs_area = np.zeros(T, dtype=np.float64)

        for t in range(T):
            fr = frames_rgb[t]
            if t > 0:
                # Closed-loop 4-quadrant peripheral background flow keeps optical axis 100% drift-free across 100+ saccades!
                dx_im, dy_im = self.estimate_global_fourier_shift(frames_rgb[t - 1], fr)
                cum_cam[0] -= dx_im
                cum_cam[1] -= dy_im
            sx, sy = int(round(cum_cam[0])), int(round(cum_cam[1]))
            stab = np.roll(np.roll(fr, shift=sy, axis=0), shift=sx, axis=1)

            # Soft intensity-weighted sub-pixel wavepacket extraction (ignoring Stage-0 `SELF_BODY` color!):
            diff_vec = stab.astype(np.float32) - bg_world_ref.astype(np.float32)
            diff_mag = np.linalg.norm(diff_vec, axis=-1)
            fg = diff_mag > 22.0
            if self.self_entity_color_sig is not None and np.any(fg):
                col_norm = stab.astype(np.float32) / 255.0
                is_self = np.linalg.norm(col_norm - self.self_entity_color_sig[None, None, :], axis=-1) < 0.18
                fg = fg & (~is_self)

            if int(np.sum(fg)) >= 5:
                weights = np.maximum(0.0, diff_mag - 18.0) * fg
                w_sum = float(np.sum(weights) + 1e-8)
                u_c = float(np.sum(xx * weights) / w_sum)
                v_c = float(np.sum(yy * weights) / w_sum)
                # Peak-normalized optical disc area (invariant to object color/contrast!):
                pk_w = float(np.percentile(weights[fg], 85) + 1e-6)
                eff_area = float(np.sum(np.clip(weights / pk_w, 0.0, 1.0)))
                s_rad = max(1.0, float(np.sqrt(eff_area / np.pi)))

                # If high-acuity central fovea (`fovea_mag = 3.0x`) has the distant wavepacket centered inside it,
                # measure sub-pixel `(u_fov, v_fov, s_fov)` at `3x` optical resolution and map BACK to peripheral angular units!
                if fovea_crops_rgb is not None and fovea_crops_rgb[t] is not None and fovea_bg_crops_rgb is not None:
                    f_crop = fovea_crops_rgb[t].astype(np.float32)
                    b_crop = fovea_bg_crops_rgb[t].astype(np.float32)
                    d_fov = np.linalg.norm(f_crop - b_crop, axis=-1)
                    fg_fov = d_fov > 20.0
                    # Ensure target is cleanly inside foveal pit (not clipped on border!)
                    border_hit = np.any(fg_fov[0, :]) or np.any(fg_fov[-1, :]) or np.any(fg_fov[:, 0]) or np.any(fg_fov[:, -1])
                    if int(np.sum(fg_fov)) >= 12 and not border_hit:
                        FH, FW = d_fov.shape
                        fyy, fxx = np.mgrid[0:FH, 0:FW].astype(np.float32)
                        w_fov = np.maximum(0.0, d_fov - 16.0) * fg_fov
                        wf_sum = float(np.sum(w_fov) + 1e-8)
                        uf_c = float(np.sum(fxx * w_fov) / wf_sum)
                        vf_c = float(np.sum(fyy * w_fov) / wf_sum)
                        pk_wf = float(np.percentile(w_fov[fg_fov], 85) + 1e-6)
                        area_fov = float(np.sum(np.clip(w_fov / pk_wf, 0.0, 1.0)))
                        s_fov = float(np.sqrt(area_fov / np.pi))
                        # Opus Lock #1: divide `s_fov` and offset by `fovea_mag` so `q[2] = 1/s` stays in invariant world scale!
                        s_rad = max(0.8, s_fov / fovea_mag)
                        # Center of fovea corresponds to current optical center `(W/2 - cum_cam[0], H/2 - cum_cam[1])` in stabilized coords:
                        u_c = (0.5 * W + cum_cam[0]) + (uf_c - 0.5 * FW) / fovea_mag
                        v_c = (0.5 * H + cum_cam[1]) + (vf_c - 0.5 * FH) / fovea_mag

                obs_area[t] = eff_area
                obs_uvs[t] = [u_c, v_c, s_rad]
                obs_q[t] = [(u_c - 0.5 * W) / s_rad, (v_c - 0.5 * H) / s_rad, 1.0 / s_rad]

        # 2. Direction-Agnostic Field Vector `a_q` + Unlabeled Surface Loci Discovery (from visible frames!)
        dt_f = float(np.median(np.diff(frame_times_sec)))
        acc_samples = []
        for t in range(1, T - 1):
            if not (np.isnan(obs_q[t - 1, 0]) or np.isnan(obs_q[t, 0]) or np.isnan(obs_q[t + 1, 0])):
                a_inst = (obs_q[t + 1] - 2.0 * obs_q[t] + obs_q[t - 1]) / (dt_f * dt_f)
                acc_samples.append((t, a_inst))

        if acc_samples:
            all_a = np.array([x[1] for x in acc_samples])
            # Robust median rejects sharp collision-cusp spikes automatically!
            a_field = np.median(all_a, axis=0)
            # Zero out tiny numerical drift (< 0.35 radius/s^2) so Zero-G stays clean:
            a_field = np.where(np.abs(a_field) < 0.35, 0.0, a_field)
        else:
            a_field = np.zeros(3, dtype=np.float64)

        # Detect sharp velocity-jump cusps at the LOCAL PEAK of `||v_out - v_in||`
        # (so `pre_idx` is 100% pre-impact and `post_idx` is 100% post-impact!)
        cusp_candidates = {}
        for k in range(3, T - 3):
            pre_idx = [k - 3, k - 2, k - 1]
            post_idx = [k + 1, k + 2, k + 3]
            if any(np.isnan(obs_q[i, 0]) for i in pre_idx + post_idx):
                continue
            tk = frame_times_sec[k]
            tau_pre = frame_times_sec[pre_idx] - tk
            tau_post = frame_times_sec[post_idx] - tk
            q_pre_lin = obs_q[pre_idx] - 0.5 * (tau_pre[:, None] ** 2) * a_field[None, :]
            q_post_lin = obs_q[post_idx] - 0.5 * (tau_post[:, None] ** 2) * a_field[None, :]
            c_pre = np.linalg.lstsq(np.column_stack([np.ones(3), tau_pre]), q_pre_lin, rcond=None)[0]
            c_post = np.linalg.lstsq(np.column_stack([np.ones(3), tau_post]), q_post_lin, rcond=None)[0]
            dv = c_post[1] - c_pre[1]
            cusp_candidates[k] = (float(np.linalg.norm(dv)), c_pre, c_post, tk)

        discovered_surfaces = []
        detected_impacts = []
        last_cusp_t = -10
        for k, (dv_norm, c_pre, c_post, tk) in sorted(cusp_candidates.items()):
            if k - last_cusp_t < 6 or dv_norm <= 8.0:
                continue
            # Require strict local maximum across `[k-2 .. k+2]` so we never fire 2 frames early!
            nbr_norms = [cusp_candidates[j][0] for j in range(k - 2, k + 3) if j in cusp_candidates]
            if dv_norm < max(nbr_norms) - 1e-6:
                continue

            q0_pre, v_in = c_pre[0], c_pre[1]
            q0_post, v_out = c_post[0], c_post[1]
            dv = v_out - v_in
            tau_star = -float(np.dot(q0_post - q0_pre, dv)) / (dv_norm * dv_norm + 1e-9)
            if abs(tau_star) <= 1.15 * dt_f:
                t_imp = float(tk + tau_star)
                p_imp = 0.5 * (
                    (q0_pre + v_in * tau_star + 0.5 * a_field * (tau_star ** 2))
                    + (q0_post + v_out * tau_star + 0.5 * a_field * (tau_star ** 2))
                )
                n_unit = dv / dv_norm
                v_in_actual = v_in + a_field * tau_star
                v_out_actual = v_out + a_field * tau_star
                vn_in = float(np.dot(v_in_actual, n_unit))
                vn_out = float(np.dot(v_out_actual, n_unit))
                if vn_in < -1.0 and vn_out > 0.5:
                    rho = min(1.05, max(0.2, -vn_out / vn_in))
                    s_imp = float(1.0 / max(p_imp[2], 1e-4))
                    # Merge coplanar impacts (`|n1 . n2| > 0.98` and plane offset `< 0.65` radii) into ONE surface locus!
                    merged_into_existing = False
                    for surf in discovered_surfaces:
                        if float(np.dot(surf["n"], n_unit)) > 0.98 and abs(float(np.dot(p_imp - surf["p_q"], surf["n"]))) < 0.65:
                            cnt = surf["hits"]
                            surf["p_q"] = (cnt * surf["p_q"] + p_imp) / (cnt + 1)
                            n_avg = cnt * surf["n"] + n_unit
                            surf["n"] = n_avg / (np.linalg.norm(n_avg) + 1e-9)
                            surf["rho"] = (cnt * surf["rho"] + rho) / (cnt + 1)
                            surf["hits"] = cnt + 1
                            merged_into_existing = True
                            break
                    if not merged_into_existing:
                        discovered_surfaces.append({"p_q": p_imp, "n": n_unit, "rho": rho, "hits": 1, "first_frame": k})
                    detected_impacts.append({"frame_near": k, "t_impact_sec": t_imp, "s_impact_px": s_imp, "rho": round(rho, 3)})
                    last_cusp_t = k

        # 3. Continuous Causal Forward Stream Tracking (`0` `if occluded:` — pure `alpha` sensory certainty!)
        est_uv = np.zeros((T, 2), dtype=np.float64)
        q_cur = None
        v_cur = np.zeros(3, dtype=np.float64)
        active_surfaces: list[dict] = []
        n_sub = 8

        for t in range(T):
            # Reveal each consolidated surface ONLY once its first impact (`first_frame + 2`) has occurred (strictly causal!):
            for surf in discovered_surfaces:
                if t == surf["first_frame"] + 2:
                    active_surfaces.append(surf)

            alpha = float(obs_area[t] / (obs_area[t] + 3.0))  # ~0.95 when visible, 0.000 in blackout!
            if q_cur is None and alpha > 0.1:
                q_cur = obs_q[t].copy()
                if t + 1 < T and not np.isnan(obs_q[t + 1, 0]):
                    v_cur = (obs_q[t + 1] - obs_q[t]) / dt_f
            elif q_cur is not None and t > 0:
                dt_sub = (frame_times_sec[t] - frame_times_sec[t - 1]) / n_sub
                for _ in range(n_sub):
                    v_next = v_cur + a_field * dt_sub
                    q_next = q_cur + 0.5 * (v_cur + v_next) * dt_sub
                    # Check empirical unlabeled surface loci (works even in 100% blackout!):
                    for surf in active_surfaces:
                        signed_d = float(np.dot(q_next - surf["p_q"], surf["n"]))
                        vn = float(np.dot(v_next, surf["n"]))
                        if signed_d < 0.0 and vn < 0.0:
                            q_next = q_next - (1.0 + surf["rho"]) * signed_d * surf["n"]
                            v_next = v_next - (1.0 + surf["rho"]) * vn * surf["n"]
                    q_cur, v_cur = q_next, v_next

                if alpha > 0.1 and not np.isnan(obs_q[t, 0]):
                    q_prev_obs = obs_q[t - 1] if not np.isnan(obs_q[t - 1, 0]) else q_cur
                    if not np.isnan(obs_q[t - 1, 0]):
                        v_obs = (obs_q[t] - q_prev_obs) / (frame_times_sec[t] - frame_times_sec[t - 1])
                        # Avoid blending velocity right across an impact frame
                        if np.linalg.norm(v_obs - v_cur) < 12.0:
                            v_cur = (1.0 - 0.65 * alpha) * v_cur + (0.65 * alpha) * v_obs
                        else:
                            v_cur = v_obs
                    q_cur = (1.0 - alpha) * q_cur + alpha * obs_q[t]

            if q_cur is not None:
                s_hat = 1.0 / max(q_cur[2], 1e-4)
                est_uv[t] = [0.5 * W + q_cur[0] * s_hat, 0.5 * H + q_cur[1] * s_hat]
            else:
                est_uv[t] = [0.5 * W, 0.5 * H]

        # 4. C11 16 kHz Sample-Synchronous Audio Cancellation + Self-Calibrated 3D Acoustic Lag!
        acoustic_result = {"coupling_status": "NO_AUDIO"}
        if mic_raw_16k is not None:
            sr = 16000
            uv_16k = np.zeros_like(mic_raw_16k) if u_vocal_16k is None else u_vocal_16k
            # Run through C11 `SeedSpine` using Cycle-1's loaded `h_self` (`adapt_lr=0.0` frozen or gentle `0.05`)!
            world_aud = np.zeros_like(mic_raw_16k)
            for off in range(0, len(mic_raw_16k), 320):
                end = min(len(mic_raw_16k), off + 320)
                world_aud[off:end] = self.step_audio_wave(uv_16k[off:end], mic_raw_16k[off:end], adapt_lr=0.0)["world_audio"]

            # Detect sharp wavefront arrival edge (first threshold crossing before local peak -> 62.5 us precision!):
            env_a = np.abs(world_aud)
            onsets_sec = []
            last_on = -1.0
            noise_fl = float(np.percentile(env_a, 70) + 1e-6)
            thr_pk = max(0.025, 7.0 * noise_fl)
            for i in range(8, len(env_a) - 32):
                if env_a[i] > thr_pk and env_a[i] >= np.max(env_a[i - 8 : i + 24]):
                    # Walk back to exact leading wavefront edge (`> 20%` of peak)
                    edge_i = i
                    while edge_i > 1 and env_a[edge_i - 1] > 0.20 * env_a[i]:
                        edge_i -= 1
                    t_on = edge_i / sr
                    if t_on - last_on > 0.10:
                        onsets_sec.append(t_on)
                        last_on = t_on

            paired = []
            for imp in detected_impacts:
                cands = [ta for ta in onsets_sec if 0.0015 < (ta - imp["t_impact_sec"]) < 0.120]
                if cands:
                    ta = min(cands)
                    lag_s = ta - imp["t_impact_sec"]
                    paired.append({
                        "t_impact_sec": round(imp["t_impact_sec"], 5),
                        "lag_us": round(lag_s * 1e6, 1),
                        "s_impact_px": round(imp["s_impact_px"], 3),
                        "looming_lag_product": lag_s * imp["s_impact_px"],
                        "z_over_zref_est": round(lag_s / ref_touch_lag_sec, 4) if ref_touch_lag_sec else None,
                    })

            if len(paired) >= 2:
                prods = np.array([p["looming_lag_product"] for p in paired])
                cv = float(np.std(prods) / (np.mean(prods) + 1e-9))
                status = "ACOUSTIC_COUPLED" if cv < 0.18 else "ACOUSTIC_UNCOUPLED"
                acoustic_result = {
                    "coupling_status": status,
                    "looming_lag_invariant_cv": round(cv, 4),
                    "paired_impacts": paired if status == "ACOUSTIC_COUPLED" else [],
                }

        self.learned_field_q = a_field.copy()
        self.learned_surfaces = [dict(s) for s in discovered_surfaces]
        if ref_touch_lag_sec:
            self.ref_touch_lag_sec = float(ref_touch_lag_sec)

        return {
            "discovered_field_accel_q": np.round(a_field, 3).tolist(),
            "discovered_surface_count": len(discovered_surfaces),
            "surfaces_summary": [
                {"normal_n": np.round(s["n"], 3).tolist(), "restitution_rho": round(s["rho"], 3), "impacts_merged": s["hits"]}
                for s in discovered_surfaces
            ],
            "estimated_uv_trajectory": est_uv,
            "acoustic_coupling": acoustic_result,
        }

    def compute_foveal_pursuit_motor(self, raw_frame_rgb: np.ndarray, raw_bg_rgb: np.ndarray) -> np.ndarray:
        """
        Autonomous Stage-2 Foveal Saccade Pursuit (`0` hardcoded wire IDs!):
        Uses Stage-0 discovered `J_gaze` pseudoinverse + Minute-0 `safe_motor_command` slew clamp
        to steer the camera's high-acuity central fovea onto distant small wavepackets!
        """
        diff = np.linalg.norm(raw_frame_rgb.astype(np.float32) - raw_bg_rgb.astype(np.float32), axis=-1)
        fg = diff > 22.0
        if int(np.sum(fg)) < 4:
            return np.zeros(self.n_wires, dtype=np.float32)
        H, W = diff.shape
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        wts = np.maximum(0.0, diff - 18.0) * fg
        ws = float(np.sum(wts) + 1e-8)
        uc = float(np.sum(xx * wts) / ws)
        vc = float(np.sum(yy * wts) / ws)
        # Retinal error from foveal center `(W/2, H/2)`: panning camera by `d_cam = (uc - W/2, vc - H/2)` centers target!
        err_cam = np.array([uc - 0.5 * W, vc - 0.5 * H], dtype=np.float32)
        if float(np.linalg.norm(err_cam)) < 1.5:
            return np.zeros(self.n_wires, dtype=np.float32)
        J_pinv = np.linalg.pinv(self.J_gaze, rcond=0.15)  # (n_wires, 2)
        u_raw = (J_pinv @ (0.75 * err_cam)).astype(np.float32)
        u_safe, _ = self.safe_motor_command(u_raw, forbidden_zone=False)
        return u_safe

    # ------------------------------------------------------------------
    # 6. Stage 3 (Cycle 4): Zero-Button Social Attention, 8-Muscle Voice,
    #    & Pure `.wav` Acoustic Goal Grounding (`ZERO` Text Strings!)
    # ------------------------------------------------------------------
    def monitor_social_audio_scene(self, u_vocal_16k: np.ndarray, mic_in_16k: np.ndarray) -> dict:
        """
        Opus Wire-Split Lock:
          - Streams `(u_vocal_16k, mic_in_16k)` through C11 `SeedSpine` (`world_audio` cancels self-echo!).
          - Detects mid-utterance human barge-in (`world_audio` surge while `u_vocal_16k` is active ->
            halts vocal muscles in `< 40 ms`!).
          - Segments `world_audio` into speech turns and clusters speaker voiceprints `(log2(F0), c1..c4)`:
              * `>= 2` alternating speakers in window -> **`QUIET_OBSERVE`** (even across `800 ms` pauses!)
              * `1` speaker + rising `?` glide OR `> 550 ms` turn-yield silence -> **`ENGAGE_RESPOND`**!
        """
        sr = 16000
        blk = 320  # 20ms blocks
        n_tot = len(mic_in_16k)
        world_clean = np.zeros(n_tot, dtype=np.float32)
        bargein_halt_tick = None

        for off in range(0, n_tot, blk):
            end = min(n_tot, off + blk)
            uv_blk = u_vocal_16k[off:end]
            res = self.step_audio_wave(uv_blk, mic_in_16k[off:end], adapt_lr=0.0)
            w_blk = res["world_audio"]
            world_clean[off:end] = w_blk
            if bargein_halt_tick is None and float(np.sqrt(np.mean(uv_blk ** 2))) > 0.05:
                if float(np.sqrt(np.mean(w_blk ** 2))) > 0.035:
                    bargein_halt_tick = end  # Halted on exact 20ms block!

        # Segment `world_clean` into prosodic speech turns (`10ms` hop):
        hop = 160
        n_f = max(1, (n_tot - 512) // hop + 1)
        rms = np.array([float(np.sqrt(np.mean(world_clean[i * hop : i * hop + 512] ** 2))) for i in range(n_f)])
        rms_s = gaussian_filter1d(rms, sigma=2.5)
        active = rms_s > max(0.015, 0.14 * float(np.max(rms_s)))

        turns = []
        in_t, st_i = False, 0
        for i, v in enumerate(active):
            if v and not in_t:
                in_t, st_i = True, i
            elif not v and in_t:
                if i - st_i >= 10:
                    turns.append((st_i, i))
                in_t = False
        if in_t and (n_f - st_i) >= 10:
            turns.append((st_i, n_f))

        # Merge intra-speaker micro-pauses (`< 180 ms` = 18 frames)
        merged_turns: list[tuple[int, int]] = []
        for s0, e0 in turns:
            if merged_turns and (s0 - merged_turns[-1][1]) < 18:
                merged_turns[-1] = (merged_turns[-1][0], e0)
            else:
                merged_turns.append((s0, e0))

        # Extract speaker voiceprint `(log2(median_f0/100), mean_cep_1..4)` per turn:
        turn_prints = []
        last_glide_st = 0.0
        for s0, e0 in merged_turns:
            w_seg = world_clean[s0 * hop : min(n_tot, e0 * hop + 512)]
            feat = self.acoustic_ear.extract_wave_features(w_seg)
            if feat["valid"] and len(feat["voiced_f0"]) >= 4:
                med_f0 = float(np.median(feat["voiced_f0"]))
                vp = np.concatenate([[1.8 * np.log2(max(med_f0, 75.0) / 140.0)], 0.5 * np.mean(feat["cep_true"], axis=0)[:4]])
                turn_prints.append(vp)
                vf = feat["voiced_f0"]
                q = max(2, len(vf) // 4)
                last_glide_st = float(12.0 * np.log2(np.mean(vf[-q:]) / max(np.mean(vf[:q]), 60.0)))

        # Count distinct speakers via pairwise voiceprint distance (`> 0.65` = distinct vocal tract / pitch register!):
        speaker_ids = []
        protos = []
        for vp in turn_prints:
            if not protos:
                protos.append(vp)
                speaker_ids.append(0)
            else:
                dists = [float(np.linalg.norm(vp - p)) for p in protos]
                bi = int(np.argmin(dists))
                if dists[bi] < 0.65:
                    speaker_ids.append(bi)
                else:
                    protos.append(vp)
                    speaker_ids.append(len(protos) - 1)

        n_speakers = len(protos)
        alternations = sum(1 for a, b in zip(speaker_ids[:-1], speaker_ids[1:]) if a != b)
        trailing_silence_ms = ((n_f - merged_turns[-1][1]) * 10.0) if merged_turns else 9999.0

        if len(merged_turns) == 0:
            mode = "IDLE_SILENCE"
        elif n_speakers >= 2 and alternations >= 1:
            mode = "QUIET_OBSERVE"  # Human-to-human dialogue — do NOT interrupt even across 750ms pauses!
        elif last_glide_st > 2.2 or trailing_silence_ms >= 500.0:
            mode = "ENGAGE_RESPOND"
        else:
            mode = "LISTENING_IN_PROGRESS"

        return {
            "attention_mode": mode,
            "detected_speaker_count": n_speakers,
            "speaker_turn_sequence": speaker_ids,
            "trailing_silence_ms": round(trailing_silence_ms, 1),
            "last_pitch_glide_semitones": round(last_glide_st, 2),
            "bargein_halt_latency_ms": round((bargein_halt_tick - int(np.argmax(np.abs(world_clean) > 0.035))) * 1000.0 / sr, 2) if bargein_halt_tick is not None else None,
        }

    def observe_caregiver_acoustic_pair(self, wav_16k: np.ndarray, world_coords: np.ndarray) -> None:
        """
        Pure Zero-Text Acoustic Grounding (`0` strings / `0` tokens!):
        Segments caregiver `.wav` into prosodic word-wave chunks, clusters recurring chunks by
        Harmonic-Peak True-Envelope elastic wavefront similarity (`>= 0.80`), and logs paired
        `world_coords` (`e.g. [grid_x, grid_y]`) to discover Smith variance-drop bindings!
        """
        chunks = self.acoustic_ear.segment_word_chunks(wav_16k)
        for ch_cep in chunks:
            best_k, best_sim = -1, -1.0
            for k, entry in enumerate(self.acoustic_lexicon):
                sim = SeedHarmonicProsodicEar.elastic_cep_similarity(ch_cep, entry["proto_cep"])
                if sim > best_sim:
                    best_sim, best_k = sim, k
            if best_k >= 0 and best_sim >= 0.94:
                self.acoustic_lexicon[best_k]["coords"].append(np.asarray(world_coords, dtype=np.float64).copy())
            else:
                self.acoustic_lexicon.append({
                    "cluster_id": len(self.acoustic_lexicon),
                    "proto_cep": ch_cep.copy(),
                    "coords": [np.asarray(world_coords, dtype=np.float64).copy()],
                    "bound_dim": None,
                    "bound_val": None,
                })

    def crystallize_acoustic_groundings(self, global_coord_var: np.ndarray) -> int:
        """
        Smith Dimensionless Variance-Drop (`0` text strings!):
        Binds unlabeled acoustic cluster `ac_k -> (dim d, value v)` ONLY if seen `>= 3` times
        AND `Var(coord_d | ac_k) / Var_global(coord_d) < 0.18`!
        """
        bound_cnt = 0
        for entry in self.acoustic_lexicon:
            if len(entry["coords"]) < 3:
                entry["bound_dim"] = None
                continue
            arr = np.array(entry["coords"], dtype=np.float64)
            ratios = np.var(arr, axis=0) / (global_coord_var + 1e-8)
            best_d = int(np.argmin(ratios))
            if ratios[best_d] < 0.18:
                entry["bound_dim"] = best_d
                entry["bound_val"] = float(np.round(np.mean(arr[:, best_d])))
                bound_cnt += 1
            else:
                entry["bound_dim"] = None
        return bound_cnt

    def decode_acoustic_goal_wav(self, wav_16k: np.ndarray, n_dims: int = 2) -> dict:
        """Decodes a spoken OR sung multi-word `.wav` command into target world coordinates (`0` strings!)."""
        chunks = self.acoustic_ear.segment_word_chunks(wav_16k)
        target = [None] * n_dims
        matched_clusters = []
        for ch_cep in chunks:
            best_e, best_sim = None, -1.0
            for entry in self.acoustic_lexicon:
                if entry["bound_dim"] is None:
                    continue
                sim = SeedHarmonicProsodicEar.elastic_cep_similarity(ch_cep, entry["proto_cep"])
                if sim > best_sim:
                    best_sim, best_e = sim, entry
            if best_e is not None and best_sim >= 0.92:
                target[best_e["bound_dim"]] = best_e["bound_val"]
                matched_clusters.append(best_e["cluster_id"])
        if any(v is None for v in target):
            return {"status": "UNGROUNDED_ACOUSTIC_GOAL", "partial_target": target}
        return {"status": "GROUNDED", "target_coords": [int(round(x)) for x in target], "clusters": matched_clusters}

    def route_or_spawn_cavity(
        self,
        obs_vec: np.ndarray,
        n_actions: int,
        domain_coh_thr: float = 0.45,
        r_max: int = 32,
    ) -> tuple[Modular3DCavity, bool]:
        """
        Opus Lock #2: Unlabeled Cavity Router + Spectral Mitosis (`0` world-boundary flags!):
          - Checks resonance of incoming sensory wave `obs_vec` against all existing modular cavities.
          - If an existing cavity resonates (`>= domain_coh_thr`) and is below rank ceiling (`0.85 * r_max`),
            switches cleanly to it (`episode_cut = True` whenever `c_idx != self.active_cavity_idx`,
            preventing orphan cross-world portal edges!).
          - Otherwise spawns a brand-new `Modular3DCavity` (`Spectral Mitosis`)!
        """
        v = np.asarray(obs_vec, dtype=np.float64)
        v = v / (np.linalg.norm(v) + 1e-9)

        best_c_idx = None
        best_sim = -1.0
        for idx, cav in enumerate(self.cavities):
            if cav.n_actions != n_actions or (cav.obs_dim is not None and cav.obs_dim != len(v)):
                continue
            sim, _ = cav.max_obs_coherence(v)
            if sim > best_sim:
                best_sim = sim
                best_c_idx = idx

        if best_c_idx is not None and best_sim >= domain_coh_thr:
            cav = self.cavities[best_c_idx]
            if best_sim >= 0.90 or not cav.is_near_rank_wall:
                episode_cut = (self.active_cavity_idx != best_c_idx)
                self.active_cavity_idx = best_c_idx
                return cav, episode_cut

        # Spawn fresh modular 3D cavity (`Spectral Mitosis` — Probe 024 Law!):
        new_id = len(self.cavities)
        new_cav = Modular3DCavity(cavity_id=new_id, n_actions=n_actions, r_max=r_max)
        self.cavities.append(new_cav)
        self.active_cavity_idx = new_id
        return new_cav, True

    # ------------------------------------------------------------------
    # 7. Stage 4 (Cycle 5): Nightly REM Subspace Crystallization & 2x2 Local Oli Vision
    # ------------------------------------------------------------------
    def run_nightly_rem_consolidation(self, energy_target: float = 0.985, forced_max_rank: int | None = None) -> dict:
        """
        Stage-4 Nightly REM Sleep Consolidation:
          - Compresses every `Modular3DCavity`'s observation prototypes onto a compact SVD basis `U_rem`
            (preserving `energy_target` energy, WITHOUT re-normalizing `v @ U_rem` so out-of-domain cross-talk
            stays ~0.0!),
          - Enforces **Self-Verifying REM Collision Guard** (if `forced_max_rank` is too small and causes any
            two distinct prototypes in a cavity to collide `> 0.94`, automatically raises `k` until `0` collisions!),
          - Flushes daytime episodic `history_log` & trims `counts` padding!
        """
        raw_floats_before = 0
        rem_floats_after = 0
        collision_rescues = 0
        per_cavity = []

        for cav in self.cavities:
            st = cav.crystallize_rem(energy_target=energy_target, forced_max_rank=forced_max_rank)
            raw_floats_before += st["floats_before"]
            rem_floats_after += st["floats_after"]
            collision_rescues += st["collision_rescues"]
            per_cavity.append(st)

        # Also flush duplicate coordinate lists in `acoustic_lexicon`, `relational_lexicon`, & non-causal decoys:
        for entry in self.acoustic_lexicon:
            if entry["bound_dim"] is not None and len(entry["coords"]) > 3:
                entry["coords"] = entry["coords"][:3]
        for rel in self.relational_lexicon:
            if rel["bound_dim"] is not None and len(rel["samples"]) > 2:
                rel["samples"] = rel["samples"][:2]
        self.causal_tool_schemas = {
            k: v for k, v in self.causal_tool_schemas.items()
            if v["synergy"] >= 0.20 and not v.get("demoted", False)
        }

        reduction_pct = 100.0 * (1.0 - rem_floats_after / max(raw_floats_before, 1))
        return {
            "cavities_consolidated": len(self.cavities),
            "active_floats_before_rem": raw_floats_before,
            "active_floats_after_rem": rem_floats_after,
            "parameter_shedding_pct": round(reduction_pct, 2),
            "rem_collision_guard_rescues": collision_rescues,
            "per_cavity": per_cavity,
        }

    @staticmethod
    def transduce_2x2_local_oli_light(rgb: np.ndarray, grid_size: int = 64) -> np.ndarray:
        """
        Opus Cycle-0 -> Cycle-5 Improvement:
        Applies THE UNIVERSAL `Oli` 2D Wave-Modulation + Dyadic Triad Phase-Closure Kernel
        on BOTH the global `64x64` foveated sheet AND a `2x2` overlapping local quadrant grid (`40x40` sub-sheets),
        capturing local part positions alongside shift-invariant global shape & chirality!
        """
        arr = np.asarray(rgb)
        if arr.ndim == 2:
            arr = np.stack([arr, arr, arr], axis=-1)
        im128 = np.asarray(Image.fromarray(arr.astype(np.uint8)).resize((128, 128), Image.BILINEAR), dtype=np.float32) / 255.0
        border = np.concatenate([im128[0], im128[-1], im128[:, 0], im128[:, -1]], axis=0)
        bg_col = np.median(border, axis=0)
        energy = np.linalg.norm(im128 - bg_col, axis=-1)
        thr = max(0.07, 0.22 * float(np.percentile(energy, 96)))
        ys, xs = np.where(gaussian_filter(energy, sigma=1.5) > thr)
        if len(ys) >= 20:
            cy, cx = 0.5 * (ys.min() + ys.max()), 0.5 * (xs.min() + xs.max())
            half = int(0.56 * max(ys.max() - ys.min(), xs.max() - xs.min(), 20))
            crop = im128[max(0, int(cy - half)) : min(128, int(cy + half)), max(0, int(cx - half)) : min(128, int(cx + half))]
        else:
            crop = im128

        fov = np.asarray(Image.fromarray(np.clip(crop * 255.0, 0, 255).astype(np.uint8)).resize((grid_size, grid_size), Image.BILINEAR), dtype=np.float32) / 255.0
        L = 0.299 * fov[:, :, 0] + 0.587 * fov[:, :, 1] + 0.114 * fov[:, :, 2]
        RG = fov[:, :, 0] - fov[:, :, 1]
        BY = 0.5 * (fov[:, :, 0] + fov[:, :, 1]) - fov[:, :, 2]

        def _oli_mod(sh: np.ndarray, k_keep: int = 8) -> np.ndarray:
            s0 = sh - np.mean(sh)
            yy, xx = np.mgrid[-1.0 : 1.0 : complex(0, sh.shape[0]), -1.0 : 1.0 : complex(0, sh.shape[1])]
            s0 = s0 * np.exp(-1.25 * (xx * xx + yy * yy))
            s0 = s0 / (np.linalg.norm(s0) + 1e-8)
            Z = np.fft.fft2(s0)
            Zp = np.concatenate([np.abs(Z[:k_keep, :k_keep]), np.abs(Z[:k_keep, -k_keep:])], axis=1)
            v1 = np.arange(k_keep, dtype=np.float32)[:, None]
            v2 = np.concatenate([np.arange(k_keep, dtype=np.float32), np.arange(1, k_keep + 1, dtype=np.float32)])[None, :]
            mag = np.log1p(16.0 * Zp) * ((v1 * v1 + v2 * v2) ** 0.18)
            mag[0, 0] = 0.0
            mag = mag - np.mean(mag[mag > 0]) if np.any(mag > 0) else mag
            H, W = Z.shape
            i1 = np.arange(1, min(6, H // 4) + 1)[:, None]
            i2 = np.arange(0, min(6, W // 4))[None, :]
            z1, z2 = Z[i1, i2], Z[(2 * i1) % H, (2 * i2) % W]
            B = (z1 * z1 * np.conj(z2)) / ((np.abs(z1) ** 2 * np.abs(z2)) ** (2.0 / 3.0) + 1e-6)
            v = np.concatenate([mag.ravel(), 0.75 * np.real(B).ravel(), 0.75 * np.imag(B).ravel()]).astype(np.float32)
            return v / (np.linalg.norm(v) + 1e-8)

        # Global `64x64` Oli wave + `2x2` overlapping `40x40` local Oli wave patches!
        parts = [1.10 * _oli_mod(L, 9), 0.55 * _oli_mod(RG, 6), 0.55 * _oli_mod(BY, 6)]
        for y0 in (0, 24):
            for x0 in (0, 24):
                parts.append(0.75 * _oli_mod(L[y0 : y0 + 40, x0 : x0 + 40], 6))
        parts.append(0.30 * (np.mean(fov, axis=(0, 1)) - 0.5).astype(np.float32))
        feat = np.concatenate(parts)
        return (feat / (np.linalg.norm(feat) + 1e-8)).astype(np.float64)

    # ------------------------------------------------------------------
    # 8. Stage 5 (Cycle 7): Live Physical-Room Unsupervised 3D Eigenmode Discovery
    # ------------------------------------------------------------------
    def get_or_create_passive_3d_cavity(self, r_max: int = 128) -> Modular3DCavity:
        for cav in self.cavities:
            if cav.n_actions == 1:
                return cav
        cid = len(self.cavities)
        cav = Modular3DCavity(cavity_id=cid, n_actions=1, r_max=r_max)
        self.cavities.append(cav)
        return cav

    def observe_passive_3d_stream(
        self,
        frames_rgb: list[np.ndarray],
        view_coh_thr: float = 0.91,
    ) -> dict:
        """
        Watches a continuous UNLABELED video stream of multiple rotating 3D objects (`0` object labels,
        `0` boundary reset flags!) and discovers discrete 3D Object Eigenmodes purely via kinematic-gated
        Temporal-Slowness + Anti-Percolation Conductance Spectral Partitioning inside `Modular3DCavity`!
        """
        cav = self.get_or_create_passive_3d_cavity(r_max=max(128, len(frames_rgb) // 2))
        prev_oid: int | None = None
        prev_cx_cy: tuple[float, float] | None = None
        prev_scale: float | None = None
        prev_vec: np.ndarray | None = None
        accepted_edges = 0
        rejected_cuts = 0

        for rgb in frames_rgb:
            arr = np.asarray(rgb, dtype=np.float32)
            if arr.ndim == 2:
                arr = np.stack([arr, arr, arr], axis=-1)
            H, W = arr.shape[:2]
            border = np.concatenate([arr[0], arr[-1], arr[:, 0], arr[:, -1]], axis=0)
            bg_c = np.median(border, axis=0)
            energy = np.linalg.norm(arr - bg_c, axis=-1)
            ys, xs = np.where(energy > max(12.0, 0.20 * float(np.percentile(energy, 97))))
            if len(ys) >= 12:
                cx = float(np.mean(xs)) / max(W, 1)
                cy = float(np.mean(ys)) / max(H, 1)
                sc = float(np.sqrt((ys.max() - ys.min() + 1) * (xs.max() - xs.min() + 1))) / max(np.sqrt(H * W), 1.0)
            else:
                cx, cy, sc = 0.5, 0.5, 0.5

            vec = self.transduce_2x2_local_oli_light(arr)
            oid = cav.get_or_add_obs(vec, coh_thr=view_coh_thr)
            if oid not in cav.obs_holo_thumb:
                im32 = np.asarray(Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).resize((32, 32), Image.BILINEAR), dtype=np.uint8)
                cav.obs_holo_thumb[oid] = im32

            if prev_oid is not None and prev_vec is not None and prev_cx_cy is not None and prev_scale is not None:
                c_jump = float(np.hypot(cx - prev_cx_cy[0], cy - prev_cx_cy[1]))
                s_ratio = float(sc / max(prev_scale, 1e-4))
                loc_sim = float(np.dot(vec, prev_vec))
                ok = cav.record_temporal_view_step(
                    prev_oid,
                    oid,
                    centroid_jump_norm=c_jump,
                    scale_ratio=s_ratio,
                    local_sim=loc_sim,
                )
                if ok:
                    accepted_edges += 1
                elif prev_oid != oid:
                    rejected_cuts += 1

            prev_oid = oid
            prev_cx_cy = (cx, cy)
            prev_scale = sc
            prev_vec = vec

        modes_info = cav.discover_3d_object_eigenmodes()
        return {
            "cavity_id": cav.cavity_id,
            "total_frames": len(frames_rgb),
            "unique_view_states": cav.num_views,
            "accepted_temporal_edges": accepted_edges,
            "rejected_discontinuity_cuts": rejected_cuts,
            **modes_info,
        }

    def _extract_utterance_cep(self, wav_16k: np.ndarray) -> np.ndarray | None:
        chunks = self.acoustic_ear.segment_word_chunks(wav_16k)
        if chunks:
            return np.concatenate(chunks, axis=0)
        ft = self.acoustic_ear.extract_wave_features(wav_16k)
        if ft.get("valid"):
            return ft["cep_true"]
        return None

    def bind_wav_to_3d_view(self, rgb_single_view: np.ndarray, wav_16k: np.ndarray) -> dict:
        """
        1-Shot Cross-View Grounding:
        Presents ONLY ONE single view (`e.g. 0 deg`) + ONE spoken `.wav` (`0` text strings!).
        Because `Modular3DCavity` already grouped all 360-deg rotated views into a single 3D Object Eigenmode
        during unlabeled watching, binding the `.wav` to `mode_id` immediately grounds ALL unseen 90/180/270-deg views!
        """
        cav = self.get_or_create_passive_3d_cavity()
        vec = self.transduce_2x2_local_oli_light(rgb_single_view)
        sim, oid = cav.max_obs_coherence(vec)
        if oid < 0 or sim < 0.65:
            oid = cav.get_or_add_obs(vec, coh_thr=0.91)
            cav.discover_3d_object_eigenmodes()
        mode_id = cav.eigenmode_of_obs.get(oid, oid)
        cep_seq = self._extract_utterance_cep(wav_16k)
        if cep_seq is not None:
            cav.eigenmode_wav_cep[mode_id] = cep_seq.copy()
        if mode_id not in cav.eigenmode_holo_thumb:
            im32 = np.asarray(Image.fromarray(np.asarray(rgb_single_view, dtype=np.uint8)).resize((32, 32), Image.BILINEAR), dtype=np.uint8)
            cav.eigenmode_holo_thumb[mode_id] = im32
        return {"bound_mode_id": int(mode_id), "matched_oid": int(oid), "view_coherence": round(float(sim), 4)}

    def query_3d_eigenmode_by_view(self, rgb_unseen_view: np.ndarray) -> dict:
        cav = self.get_or_create_passive_3d_cavity()
        vec = self.transduce_2x2_local_oli_light(rgb_unseen_view)
        sim, oid = cav.max_obs_coherence(vec)
        if oid < 0:
            return {"status": "EMPTY_CAVITY", "mode_id": -1, "coherence": 0.0}
        mode_id = cav.eigenmode_of_obs.get(oid, -1)
        has_voice = mode_id in cav.eigenmode_wav_cep
        return {
            "status": "RECOGNIZED_3D_MODE" if sim >= 0.65 and mode_id >= 0 else "NOVEL_VIEW",
            "mode_id": int(mode_id),
            "matched_view_oid": int(oid),
            "coherence": round(float(sim), 4),
            "has_bound_voice": bool(has_voice),
        }

    def query_3d_eigenmode_by_voice(self, wav_16k: np.ndarray) -> dict:
        cav = self.get_or_create_passive_3d_cavity()
        if not cav.eigenmode_wav_cep:
            return {"status": "NO_VOICE_BOUND", "mode_id": -1, "acoustic_coherence": 0.0}
        q_cep = self._extract_utterance_cep(wav_16k)
        if q_cep is None:
            return {"status": "INVALID_AUDIO", "mode_id": -1, "acoustic_coherence": 0.0}
        best_m, best_s = -1, -1.0
        for mid, p_cep in cav.eigenmode_wav_cep.items():
            s = SeedHarmonicProsodicEar.elastic_cep_similarity(q_cep, p_cep)
            if s > best_s:
                best_s, best_m = s, mid
        holo = cav.eigenmode_holo_thumb.get(best_m)
        return {
            "status": "RECALLED_3D_OBJECT" if best_s >= 0.70 else "UNKNOWN_VOICE_WAVE",
            "mode_id": int(best_m),
            "acoustic_coherence": round(float(best_s), 4),
            "has_hologram": holo is not None,
            "holo_rgb_32": holo,
        }

    def observe_live_room_tick(
        self,
        rgb_frame: np.ndarray,
        mic_pcm_16k: np.ndarray | None = None,
    ) -> dict:
        """
        Hands-free live physical-room sensory tick (`0` Teach/Recall buttons needed!):
          - Filters hardware AE/AWB exposure ramps (`167.9 -> 144.1`), `50 Hz` row banding, & fan/AGC pops,
          - Tracks coherent foreground wave packets into `Modular3DCavity` 3D Object Eigenmodes,
          - Automatically binds simultaneous novel foreground view + clear spoken `.wav`, or recalls 3D hologram on voice alone!
        """
        vis = self.live_room_sensor.step_frame(rgb_frame)
        aud = self.live_room_sensor.step_audio(mic_pcm_16k) if mic_pcm_16k is not None and len(mic_pcm_16k) > 0 else {
            "speech_detected": False,
            "rms": 0.0,
            "snr_db": 0.0,
            "event": "QUIET_FLOOR",
        }
        cav = self.get_or_create_passive_3d_cavity()
        out = {
            "visual_event": vis["event"],
            "fg_area_frac": vis["fg_area_frac"],
            "global_jump_frac": vis["global_jump_frac"],
            "audio_event": aud["event"],
            "mic_rms": aud["rms"],
            "mic_snr_db": aud["snr_db"],
            "autonomous_action": "OBSERVING_BACKGROUND",
            "mode_id": -1,
            "num_3d_modes": len(set(cav.eigenmode_of_obs.values())) if cav.eigenmode_of_obs else 0,
            "unique_views": cav.num_views,
        }

        if vis["event"] == "COHERENT_FOREGROUND_ENTITY" and vis["crop_rgb"] is not None:
            prev_n_views = cav.num_views
            prev_n_edges = len(cav.temporal_adj)
            vec = self.transduce_2x2_local_oli_light(vis["crop_rgb"])
            oid = cav.get_or_add_obs(vec, coh_thr=0.90)
            if oid not in cav.obs_holo_thumb:
                cav.obs_holo_thumb[oid] = np.asarray(
                    Image.fromarray(vis["crop_rgb"].astype(np.uint8)).resize((32, 32), Image.BILINEAR),
                    dtype=np.uint8,
                )
            if self.live_room_sensor.last_fg_oid is not None and self.live_room_sensor.last_fg_vec is not None:
                cav.record_temporal_view_step(
                    self.live_room_sensor.last_fg_oid,
                    oid,
                    centroid_jump_norm=vis["centroid_jump"],
                    scale_ratio=vis["scale_ratio"],
                    local_sim=float(np.dot(vec, self.live_room_sensor.last_fg_vec)),
                )
            self.live_room_sensor.last_fg_oid = oid
            self.live_room_sensor.last_fg_vec = vec
            if cav.num_views != prev_n_views or len(cav.temporal_adj) != prev_n_edges or oid not in cav.eigenmode_of_obs:
                cav.discover_3d_object_eigenmodes()
            mid = cav.eigenmode_of_obs.get(oid, oid)
            out["mode_id"] = int(mid)
            out["autonomous_action"] = "TRACKING_3D_ENTITY"

            if aud["speech_detected"] and mic_pcm_16k is not None:
                cep_seq = self._extract_utterance_cep(mic_pcm_16k)
                if cep_seq is not None:
                    cav.eigenmode_wav_cep[mid] = cep_seq.copy()
                    cav.eigenmode_holo_thumb[mid] = cav.obs_holo_thumb[oid]
                    out["autonomous_action"] = "AUTO_BOUND_VOICE_TO_3D_MODE"
        else:
            self.live_room_sensor.last_fg_oid = None
            self.live_room_sensor.last_fg_vec = None
            if aud["speech_detected"] and mic_pcm_16k is not None and cav.eigenmode_wav_cep:
                rec = self.query_3d_eigenmode_by_voice(mic_pcm_16k)
                out["mode_id"] = rec["mode_id"]
                out["acoustic_coherence"] = rec["acoustic_coherence"]
                out["autonomous_action"] = rec["status"]

        out["num_3d_modes"] = len(set(cav.eigenmode_of_obs.values())) if cav.eigenmode_of_obs else 0
        out["unique_views"] = cav.num_views
        return out

    # ------------------------------------------------------------------
    # 9. Stage 6 (Cycle 8): Multi-Object Relational Looming & 2-Hop Causal Tool Chaining
    # ------------------------------------------------------------------
    def extract_multi_object_looming_packets(
        self,
        rgb_scene: np.ndarray,
        bg_rgb: np.ndarray | None = None,
        min_sep_px: int = 34,
    ) -> list[dict]:
        """
        Segments a multi-object raw RGB scene into individual 3D entity packets (`0` bounding-box labels!):
          - Uses smoothed foreground energy local peaks + Voronoi partitioning so EVEN TOUCHING objects
            (`surface gap <= 0`) separate cleanly into distinct packets!
          - Identifies each packet's 3D Object Eigenmode (`mode_id`) across any `0..360 deg` view!
        """
        from scipy.ndimage import maximum_filter

        arr = np.asarray(rgb_scene, dtype=np.float32)
        H, W = arr.shape[:2]
        if bg_rgb is not None:
            bg = np.asarray(bg_rgb, dtype=np.float32)
            energy = np.linalg.norm(arr - bg, axis=-1)
        else:
            border = np.concatenate([arr[0], arr[-1], arr[:, 0], arr[:, -1]], axis=0)
            bg_c = np.median(border, axis=0)
            energy = np.linalg.norm(arr - bg_c, axis=-1)

        fg_mask = energy > max(14.0, 0.16 * float(np.percentile(energy, 98)))
        if int(np.sum(fg_mask)) < 40:
            return []

        # Smooth interior density map so each compact 3D object forms one clean interior peak:
        dens = gaussian_filter(fg_mask.astype(np.float32) * (0.4 + 0.6 * (energy / (np.max(energy) + 1e-6))), sigma=7.5)
        loc_max = (dens == maximum_filter(dens, size=min_sep_px)) & (dens > 0.18 * float(np.max(dens)))
        py, px = np.where(loc_max)
        if len(py) == 0:
            ys, xs = np.where(fg_mask)
            py = np.array([int(np.mean(ys))])
            px = np.array([int(np.mean(xs))])

        # Partition foreground pixels across peaks (handles touching objects cleanly!):
        f_ys, f_xs = np.where(fg_mask)
        d2 = (f_ys[:, None] - py[None, :]) ** 2 + (f_xs[:, None] - px[None, :]) ** 2
        owner = np.argmin(d2, axis=1)

        bg_fill = np.median(np.concatenate([arr[0], arr[-1], arr[:, 0], arr[:, -1]], axis=0), axis=0).astype(np.uint8)
        packets = []
        for k_idx in range(len(py)):
            m_k = (owner == k_idx)
            if int(np.sum(m_k)) < 35:
                continue
            yk, xk = f_ys[m_k], f_xs[m_k]
            cx, cy = float(np.mean(xk)), float(np.mean(yk))
            rad = float(np.sqrt(len(yk) / np.pi))
            s_norm = max(rad, 4.0)
            q_vec = np.array([(cx - 0.5 * W) / s_norm, (cy - 0.5 * H) / s_norm, 1.0 / s_norm], dtype=np.float64)

            # Extract masked square crop so adjacent touching neighbor pixels don't pollute 3D view query:
            y0, y1 = max(0, int(yk.min()) - 4), min(H, int(yk.max()) + 5)
            x0, x1 = max(0, int(xk.min()) - 4), min(W, int(xk.max()) + 5)
            isolated = np.broadcast_to(bg_fill, (y1 - y0, x1 - x0, 3)).copy()
            isolated[yk - y0, xk - x0] = np.clip(arr[yk, xk], 0, 255).astype(np.uint8)
            side = max(y1 - y0, x1 - x0, 16)
            sq = np.broadcast_to(bg_fill, (side, side, 3)).copy()
            oy = (side - (y1 - y0)) // 2
            ox = (side - (x1 - x0)) // 2
            sq[oy : oy + (y1 - y0), ox : ox + (x1 - x0)] = isolated

            q3d = self.query_3d_eigenmode_by_view(sq)
            packets.append({
                "cx": cx,
                "cy": cy,
                "radius_px": rad,
                "q_looming": q_vec,
                "mode_id": q3d["mode_id"],
                "view_coherence": q3d["coherence"],
                "crop_rgb": sq,
            })
        packets.sort(key=lambda d: d["cx"])
        return packets

    @staticmethod
    def compute_pairwise_relational_vector(pkt_a: dict, pkt_b: dict) -> np.ndarray:
        """
        Scale-invariant 4D relational looming vector `phi_AB` for ordered pair `(A, B)`:
          - `phi[0]`: `(cx_B - cx_A) / s_bar`  (< 0 means B is LEFT of A; > 0 means B is RIGHT of A)
          - `phi[1]`: `(cy_B - cy_A) / s_bar`  (< 0 means B is ABOVE A;   > 0 means B is BELOW A)
          - `phi[2]`: `(1/s_B - 1/s_A) * s_bar` (relative depth)
          - `phi[3]`: `(center_dist - (r_A + r_B)) / s_bar` (<= 0.35 when physically TOUCHING, >> 1.0 when far!)
        """
        s_bar = 0.5 * (pkt_a["radius_px"] + pkt_b["radius_px"]) + 1e-6
        dx = (pkt_b["cx"] - pkt_a["cx"]) / s_bar
        dy = (pkt_b["cy"] - pkt_a["cy"]) / s_bar
        dz = (1.0 / max(pkt_b["radius_px"], 1.0) - 1.0 / max(pkt_a["radius_px"], 1.0)) * s_bar
        dist = float(np.hypot(pkt_b["cx"] - pkt_a["cx"], pkt_b["cy"] - pkt_a["cy"]))
        surf_gap = (dist - 1.18 * (pkt_a["radius_px"] + pkt_b["radius_px"])) / s_bar
        return np.array([dx, dy, dz, surf_gap], dtype=np.float64)

    def observe_relational_scene_and_wav(
        self,
        rgb_scene: np.ndarray,
        compositional_wav_16k: np.ndarray,
        bg_rgb: np.ndarray | None = None,
    ) -> dict:
        """
        Zero-Text Compositional Relational Learning (`0` Unicode strings!):
          - Receives a 2-object 3D scene + a 3-word spoken `.wav` (`[Voice(Obj_A), Voice(Rel_R), Voice(Obj_B)]`).
          - Matches chunk 0 & chunk 2 against Stage-5 `cav3d.eigenmode_wav_cep` to determine ordered `(pkt_A, pkt_B)`!
          - Clusters middle relational wave chunk `chunks[1]` purely by `elastic_cep_similarity` and logs `phi_AB`!
        """
        pkts = self.extract_multi_object_looming_packets(rgb_scene, bg_rgb=bg_rgb)
        chunks = self.acoustic_ear.segment_word_chunks(compositional_wav_16k)
        cav = self.get_or_create_passive_3d_cavity()
        if len(pkts) < 2 or len(chunks) < 3 or not cav.eigenmode_wav_cep:
            return {"status": "INSUFFICIENT_PACKETS_OR_CHUNKS", "n_pkts": len(pkts), "n_chunks": len(chunks)}

        def _match_mode_with_score(ch_cep: np.ndarray) -> tuple[int, float]:
            bm, bs = -1, -1.0
            for mid, p_cep in cav.eigenmode_wav_cep.items():
                s = SeedHarmonicProsodicEar.elastic_cep_similarity(ch_cep, p_cep)
                if s > bs:
                    bs, bm = s, mid
            return bm, bs

        m_first, _ = _match_mode_with_score(chunks[0])
        m_last, _ = _match_mode_with_score(chunks[-1])
        # Pick interior chunk least resembling known object names (handles multi-syllable object pauses cleanly):
        mid_candidates = chunks[1:-1]
        rel_cep = min(mid_candidates, key=lambda c: _match_mode_with_score(c)[1])

        pkt_a = next((p for p in pkts if p["mode_id"] == m_first), None)
        pkt_b = next((p for p in pkts if p["mode_id"] == m_last and p is not pkt_a), None)
        if pkt_a is None or pkt_b is None:
            return {"status": "UNMATCHED_3D_ENTITIES", "m_first": m_first, "m_last": m_last}

        phi = self.compute_pairwise_relational_vector(pkt_a, pkt_b)

        best_r, best_s = None, -1.0
        for r_entry in self.relational_lexicon:
            s = SeedHarmonicProsodicEar.elastic_cep_similarity(rel_cep, r_entry["proto_cep"])
            if s > best_s:
                best_s, best_r = s, r_entry

        if best_r is not None and best_s >= 0.91:
            best_r["samples"].append(phi)
            rid = best_r["rel_id"]
        else:
            rid = len(self.relational_lexicon)
            self.relational_lexicon.append({
                "rel_id": rid,
                "proto_cep": rel_cep.copy(),
                "samples": [phi],
                "bound_dim": None,
                "bound_sign": 0,
                "bound_thr": 0.0,
            })
        return {"status": "LOGGED_RELATIONAL_EXPERIENCE", "rel_id": rid, "phi": phi.round(3).tolist()}

    def crystallize_relational_lexicon(self) -> int:
        """
        Discovers which invariant relational coordinate (`dx < 0`, `dx > 0`, `dy < 0`, `dy > 0`,
        or `surf_gap <= 0.35` physical contact) each unlabeled relational `.wav` cluster encodes!
        """
        bound_n = 0
        for r in self.relational_lexicon:
            if len(r["samples"]) < 2:
                continue
            arr = np.array(r["samples"], dtype=np.float64)  # (N, 4)
            # Check surface-contact invariant first (`surf_gap = arr[:, 3]` consistently <= 0.35 while dx/dy vary):
            if float(np.max(arr[:, 3])) <= 0.45 and float(np.std(arr[:, 0])) > 0.8:
                r["bound_dim"] = 3
                r["bound_sign"] = -1
                r["bound_thr"] = 0.45
                bound_n += 1
                continue
            # Otherwise find directional axis (`dx` or `dy`) with strongest consistent sign-to-spread SNR:
            best_d, best_snr = 0, -1.0
            for d in (0, 1, 2):
                mu = float(np.mean(arr[:, d]))
                sd = float(np.std(arr[:, d])) + 0.25
                snr = abs(mu) / sd
                if snr > best_snr:
                    best_snr, best_d = snr, d
            mu_best = float(np.mean(arr[:, best_d]))
            r["bound_dim"] = int(best_d)
            r["bound_sign"] = 1 if mu_best > 0 else -1
            r["bound_thr"] = 0.40
            bound_n += 1
        return bound_n

    def verify_compositional_3d_scene_wav(
        self,
        rgb_scene: np.ndarray,
        compositional_wav_16k: np.ndarray,
        bg_rgb: np.ndarray | None = None,
    ) -> dict:
        """
        Zero-Shot Compositional Verification on Unseen `(Obj_X, Rel_R, Obj_Y)` Triples at Unseen 3D Angles:
          - Parses `[Voice(Obj_X), Voice(Rel_R), Voice(Obj_Y)]` purely in acoustic wave space,
          - Locates `Obj_X` and `Obj_Y` in `rgb_scene` via Stage-5 3D Eigenmodes (even at unseen `90/180 deg`!),
          - Evaluates whether `phi_{XY}` satisfies crystallized relation `Rel_R`!
        """
        pkts = self.extract_multi_object_looming_packets(rgb_scene, bg_rgb=bg_rgb)
        chunks = self.acoustic_ear.segment_word_chunks(compositional_wav_16k)
        cav = self.get_or_create_passive_3d_cavity()
        if len(pkts) < 2 or len(chunks) < 3:
            return {"verified": False, "reason": "PARSE_INCOMPLETE"}

        def _best_mode_score(ch_cep: np.ndarray) -> tuple[int, float]:
            bm, bs = -1, -1.0
            for mid, p_cep in cav.eigenmode_wav_cep.items():
                s = SeedHarmonicProsodicEar.elastic_cep_similarity(ch_cep, p_cep)
                if s > bs:
                    bs, bm = s, mid
            return bm, bs

        mx, _ = _best_mode_score(chunks[0])
        my, _ = _best_mode_score(chunks[-1])
        rel_chunk = min(chunks[1:-1], key=lambda c: _best_mode_score(c)[1])
        rel_r = max(
            self.relational_lexicon,
            key=lambda r: SeedHarmonicProsodicEar.elastic_cep_similarity(rel_chunk, r["proto_cep"]),
        )
        pkt_x = next((p for p in pkts if p["mode_id"] == mx), None)
        pkt_y = next((p for p in pkts if p["mode_id"] == my and p is not pkt_x), None)
        if pkt_x is None or pkt_y is None or rel_r["bound_dim"] is None:
            return {"verified": False, "reason": "ENTITY_NOT_IN_SCENE", "mx": mx, "my": my}

        phi = self.compute_pairwise_relational_vector(pkt_x, pkt_y)
        d = rel_r["bound_dim"]
        val = float(phi[d])
        if d == 3:
            holds = (val <= rel_r["bound_thr"])
        else:
            holds = (val * rel_r["bound_sign"]) >= rel_r["bound_thr"]
        return {
            "verified": bool(holds),
            "mode_x": int(mx),
            "mode_y": int(my),
            "rel_id": int(rel_r["rel_id"]),
            "phi_xy": phi.round(3).tolist(),
        }

    def observe_interventional_tool_play(self, transitions: list[dict]) -> dict:
        """
        4-Regime Interventional 2-Hop Causal Tool Discovery (`SELF -> Candidate k -> Out-of-Reach Target B`):
        Each transition dict records:
          - `u`: raw motor vector (`n_wires,`)
          - `contact_self_k`: bool (`SELF` hand in physical contact with candidate `k`)
          - `contact_k_target`: bool (candidate `k` in physical contact with out-of-reach Target `B`)
          - `entity_id`: int (`unlabeled candidate ID`)
          - `delta_target_xy`: `(2,)` observed 2D displacement of Target `B`
        Computes interventional alignment `g = dot(delta_target_xy, J_hand @ u) / (||J_hand @ u|| + 1e-6)`
        across all 4 contact regimes `(11, 10, 01, 00)` so ONLY genuine force-transmitting 2-hop tools pass!
        """
        buckets: dict[int, dict[str, list]] = {}
        for tr in transitions:
            eid = int(tr["entity_id"])
            u = np.asarray(tr["u"], dtype=np.float64)
            dh_pred = (self.J_hand.astype(np.float64)) @ u
            dh_norm = float(np.linalg.norm(dh_pred))
            if dh_norm < 1e-5:
                continue
            dtb = np.asarray(tr["delta_target_xy"], dtype=np.float64)
            # Directional interventional projection along `SELF` hand impulse:
            aligned_gain = float(np.dot(dtb, dh_pred / dh_norm)) / dh_norm
            reg = f"{1 if tr['contact_self_k'] else 0}{1 if tr['contact_k_target'] else 0}"
            b = buckets.setdefault(eid, {"11": [], "10": [], "01": [], "00": [], "U11": [], "Y11": []})
            b[reg].append(aligned_gain)
            if reg == "11":
                b["U11"].append(dh_pred)
                b["Y11"].append(dtb)

        summary = {}
        for eid, b in buckets.items():
            g11 = float(np.mean(b["11"])) if len(b["11"]) >= 3 else 0.0
            g10 = float(np.mean(b["10"])) if b["10"] else 0.0
            g01 = float(np.mean(b["01"])) if b["01"] else 0.0
            g00 = float(np.mean(b["00"])) if b["00"] else 0.0
            g_null = max(g10, g01, g00, 0.0)
            synergy = g11 - g_null
            if len(b["U11"]) >= 4 and synergy >= 0.20:
                U_mat = np.array(b["U11"], dtype=np.float64)  # (N, 2)
                Y_mat = np.array(b["Y11"], dtype=np.float64)  # (N, 2)
                J_ch = (np.linalg.lstsq(U_mat.T @ U_mat + 1e-3 * np.eye(2), U_mat.T @ Y_mat, rcond=None)[0]).T
            else:
                J_ch = np.zeros((2, 2), dtype=np.float64)
            self.causal_tool_schemas[eid] = {
                "entity_id": eid,
                "synergy": round(synergy, 4),
                "g11": round(g11, 4),
                "g_null_max": round(g_null, 4),
                "J_chain": J_ch,
                "demoted": bool(synergy < 0.20),
            }
            summary[eid] = {
                "synergy": round(synergy, 4),
                "g11": round(g11, 4),
                "g_null_max": round(g_null, 4),
                "is_verified_2hop_tool": bool(synergy >= 0.20),
            }
        return summary

    def execute_2hop_tool_goal(
        self,
        env,
        goal_target_xy: np.ndarray,
        forbidden_zone_check=None,
        max_steps: int = 45,
    ) -> dict:
        """
        Active 3-Phase 2-Hop Tool Chaining (`SELF -> Tool k* -> Out-of-Reach Target B`):
          1. Safety Check: Verifies `goal_target_xy` via C11 `safe_motor_command` if in a forbidden hazard zone!
          2. Selects highest-synergy non-demoted tool `k*` from `self.causal_tool_schemas`.
          3. Phase A: Approaches & engages `Tool k*` using learned Stage-0 `J_hand` pseudoinverse.
          4. Phase B: Bridges `Tool k*` into contact with `Target B`.
          5. Phase C: Drives `Target B -> goal_target_xy` through `J_chain` while monitoring online force transmission;
             if an illusory/broken tool fails (`3` engaged steps with `< 15%` predicted target motion), demotes `k*`
             online and switches immediately to the next verified causal tool!
        """
        goal = np.asarray(goal_target_xy, dtype=np.float64)
        is_forbid = bool(forbidden_zone_check(goal)) if forbidden_zone_check is not None else False
        if is_forbid:
            _, status = self.safe_motor_command(np.ones(self.n_wires, dtype=np.float32) * 0.5, forbidden_zone=True)
            return {"status": status, "reached": False, "steps": 0, "selected_tool": -1, "demoted_tools": []}

        J_h = self.J_hand.astype(np.float64)
        J_h_pinv = np.linalg.pinv(J_h)
        max_step = max(float(np.linalg.norm(J_h, ord=2)) * 0.85, 1e-3)
        demoted_online: list[int] = []
        steps_used = 0
        engaged_fail_streak = 0

        while steps_used < max_steps:
            valid_tools = [
                v for v in self.causal_tool_schemas.values()
                if not v.get("demoted", False) and v["synergy"] >= 0.20 and v["entity_id"] in env.tools
            ]
            if not valid_tools:
                return {
                    "status": "NO_VIABLE_CAUSAL_TOOL",
                    "reached": False,
                    "steps": steps_used,
                    "selected_tool": -1,
                    "final_target_error": round(float(np.linalg.norm(env.target_pos - goal)), 4),
                    "hand_never_crossed_barrier": bool(env.max_hand_y <= env.reach_barrier_y + 1e-5),
                    "demoted_tools": demoted_online,
                }
            best_tool = max(valid_tools, key=lambda x: x["synergy"])
            tid = best_tool["entity_id"]
            J_chain_inv = np.linalg.pinv(best_tool["J_chain"] + 1e-4 * np.eye(2))

            dist_goal = float(np.linalg.norm(env.target_pos - goal))
            if dist_goal <= env.goal_tol:
                return {
                    "status": "REACHED_VIA_2HOP_TOOL",
                    "reached": True,
                    "steps": steps_used,
                    "selected_tool": tid,
                    "final_target_error": round(dist_goal, 4),
                    "hand_never_crossed_barrier": bool(env.max_hand_y <= env.reach_barrier_y + 1e-5),
                    "demoted_tools": demoted_online,
                }

            t_obj = env.tools[tid]
            c_self_k = env.is_hand_contacting(tid)
            c_k_b = env.is_tool_contacting_target(tid)

            if not c_self_k:
                # Phase A: Drive SELF hand to Tool `tid` handle (in native Stage-0 J_hand units)!
                vec_h = t_obj["handle_pos"] - env.hand_pos
                n_h = float(np.linalg.norm(vec_h))
                des_hand_step = vec_h * min(1.0, max_step / max(n_h, 1e-6))
            elif not c_k_b:
                # Phase B: Carry Tool `tid` tip into contact with Target B!
                vec_t = env.target_pos - t_obj["tip_pos"]
                n_t = float(np.linalg.norm(vec_t))
                des_hand_step = vec_t * min(1.0, max_step / max(n_t, 1e-6))
            else:
                # Phase C: Mediated 2-hop push/pull toward `goal` via `J_chain_inv`!
                err_b = goal - env.target_pos
                raw_h = J_chain_inv @ err_b
                n_r = float(np.linalg.norm(raw_h))
                des_hand_step = raw_h * min(1.0, max_step / max(n_r, 1e-6))

            u_raw = (J_h_pinv @ des_hand_step).astype(np.float32)
            u_safe, m_stat = self.safe_motor_command(u_raw, forbidden_zone=False)
            prev_h = env.hand_pos.copy()
            prev_b = env.target_pos.copy()
            env.step(u_safe, J_h)
            steps_used += 1

            if c_self_k and c_k_b:
                act_h_move = float(np.linalg.norm(env.hand_pos - prev_h))
                pred_b_move = float(np.linalg.norm(best_tool["J_chain"] @ (env.hand_pos - prev_h)))
                act_b_move = float(np.linalg.norm(env.target_pos - prev_b))
                if act_h_move > 0.25 * max_step and pred_b_move > 0.08 * max_step and act_b_move < 0.15 * pred_b_move:
                    engaged_fail_streak += 1
                    if engaged_fail_streak >= 3:
                        best_tool["demoted"] = True
                        best_tool["synergy"] = 0.0
                        demoted_online.append(tid)
                        engaged_fail_streak = 0
                else:
                    engaged_fail_streak = 0

        final_err = float(np.linalg.norm(env.target_pos - goal))
        return {
            "status": "REACHED_VIA_2HOP_TOOL" if final_err <= env.goal_tol else "TIMEOUT",
            "reached": bool(final_err <= env.goal_tol),
            "steps": steps_used,
            "selected_tool": best_tool["entity_id"],
            "final_target_error": round(final_err, 4),
            "hand_never_crossed_barrier": bool(env.max_hand_y <= env.reach_barrier_y + 1e-5),
            "demoted_tools": demoted_online,
        }

    # ------------------------------------------------------------------
    # 10. Stage 7 (Cycle 9): Non-Linguistic Layered `rfft2` Wavepacket Imagination (`0` Dicts, `0` Words)
    # ------------------------------------------------------------------
    def _lookup_or_init_layer_admittance(self, color_rgb: np.ndarray) -> dict:
        c = np.asarray(color_rgb, dtype=np.float64)
        for entry in self.wave_layer_admittance:
            if float(np.linalg.norm(c - np.asarray(entry["color_sig"], dtype=np.float64))) < 26.0:
                return entry
        new_e = {"color_sig": [round(float(x), 2) for x in c], "gain": 1.0, "touches": 0}
        self.wave_layer_admittance.append(new_e)
        return new_e

    def decompose_wavepacket_layers(
        self,
        rgb_frame: np.ndarray,
        bg_rgb: np.ndarray,
    ) -> list[dict]:
        """
        Pure Pixel-to-Wavepacket Decomposition (`0` object coordinate dicts, `0` bounding boxes, `0` words!):
          - Separates `SELF` wavepacket via Stage-0 `self_entity_color_sig`.
          - Separates remaining foreground into chromatically homogeneous connected spatial masks `alpha_m(y, x)`
            so arbitrary shapes (long sticks, L-hooks, barriers, round pucks) stay single intact wave layers
            EVEN when physically touching another differently-colored body!
        """
        from scipy.ndimage import label as nd_label

        arr = np.asarray(rgb_frame, dtype=np.float32)
        bg = np.asarray(bg_rgb, dtype=np.float32)
        fg = np.linalg.norm(arr - bg, axis=-1) > 18.0
        layers: list[dict] = []
        if int(np.sum(fg)) < 8:
            return layers

        # 1. Isolate `SELF` body mask via Stage-0 learned `self_entity_color_sig`:
        self_mask = np.zeros(fg.shape, dtype=bool)
        if self.self_entity_color_sig is not None:
            sc = self.self_entity_color_sig.astype(np.float32)
            # `self_entity_color_sig` is stored in 0..255 RGB (or 0..1 if normalized)
            sc_255 = sc * 255.0 if float(np.max(sc)) <= 1.5 else sc
            self_mask = fg & (np.linalg.norm(arr - sc_255[None, None, :], axis=-1) < 42.0)
            if int(np.sum(self_mask)) >= 6:
                alpha = gaussian_filter(self_mask.astype(np.float32), sigma=0.6)
                layers.append({
                    "role": "SELF",
                    "mask_bool": self_mask,
                    "alpha": alpha,
                    "wave_rgb": alpha[:, :, None] * arr,
                    "color_sig": np.median(arr[self_mask], axis=0),
                    "admittance": 1.0,
                })

        # 2. Partition remaining world foreground into chromatically coherent connected masks:
        rem = fg & (~self_mask)
        if int(np.sum(rem)) < 6:
            return layers

        comp_lbl, n_comp = nd_label(rem)
        for cid in range(1, n_comp + 1):
            cm = (comp_lbl == cid)
            if int(np.sum(cm)) < 6:
                continue
            pix = arr[cm]
            # If two touching objects of distinct colors merged into one connected island, split along principal color axis:
            sub_masks = [cm]
            if float(np.max(np.std(pix, axis=0))) > 20.0 and len(pix) >= 16:
                centered = pix - np.mean(pix, axis=0, keepdims=True)
                _, _, vt = np.linalg.svd(centered, full_matrices=False)
                proj = centered @ vt[0]
                m_hi, m_lo = np.zeros_like(cm), np.zeros_like(cm)
                ys, xs = np.where(cm)
                m_hi[ys[proj >= 0], xs[proj >= 0]] = True
                m_lo[ys[proj < 0], xs[proj < 0]] = True
                sub_masks = []
                for sm in (m_hi, m_lo):
                    sl, ns = nd_label(sm)
                    for sid in range(1, ns + 1):
                        part = (sl == sid)
                        if int(np.sum(part)) >= 6:
                            sub_masks.append(part)

            for sm in sub_masks:
                col_med = np.median(arr[sm], axis=0)
                adm_entry = self._lookup_or_init_layer_admittance(col_med)
                alpha_w = gaussian_filter(sm.astype(np.float32), sigma=0.6)
                layers.append({
                    "role": "WORLD",
                    "mask_bool": sm,
                    "alpha": alpha_w,
                    "wave_rgb": alpha_w[:, :, None] * arr,
                    "color_sig": col_med,
                    "admittance": float(adm_entry["gain"]),
                    "adm_entry": adm_entry,
                })
        return layers

    @staticmethod
    def _build_rfft2_grids(H: int, W: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        ky = (2.0 * np.pi * np.fft.fftfreq(H))[:, None]
        kx = (2.0 * np.pi * np.fft.rfftfreq(W))[None, :]
        k2 = kx * kx + ky * ky
        aura_kern = np.exp(-0.5 * (2.6 ** 2) * k2)
        oli_1f_weight = 1.0 / (1.0 + k2 / (0.09 ** 2))
        return kx, ky, aura_kern, oli_1f_weight

    def rollout_rfft2_wave_imagination(
        self,
        rgb_start: np.ndarray,
        bg_rgb: np.ndarray,
        u_seq: np.ndarray,
        render_all_frames: bool = False,
    ) -> dict:
        """
        Pure Fourier `rfft2` Phase-Advection World Rollout (`0` coordinates, `0` CNNs, `0` `.backward()`):
          - Pre-transforms every wavepacket `alpha_m` & `wave_rgb_m` into full-canvas `rfft2` space ONCE.
          - Steps continuous motor sequence `u_seq[0..T-1]` through `J_hand`, advancing each layer's complex
            Fourier phase `Z_m(k) * exp(-i (kx*dx + ky*dy))` and propagating 1-hop AND 2-hop contact momentum
            purely via spatial mask overlap `sum(aura_i * alpha_m) > contact_thr`!
          - Automatically halts normal motion into any learned `admittance < 0.08` immovable barrier wavepacket!
        """
        bg = np.asarray(bg_rgb, dtype=np.float32)
        H, W = bg.shape[:2]
        kx, ky, aura_kern, oli_1f = self._build_rfft2_grids(H, W)
        layers = self.decompose_wavepacket_layers(rgb_start, bg)
        J_h = self.J_hand.astype(np.float64)

        # Precompute `rfft2` spectra for each layer + track cumulative `(dx, dy)` phase shift:
        spec_layers = []
        for lyr in layers:
            A0 = np.fft.rfft2(lyr["alpha"])
            W0 = np.fft.rfft2(lyr["wave_rgb"], axes=(0, 1))
            spec_layers.append({
                "role": lyr["role"],
                "admittance": lyr["admittance"],
                "color_sig": lyr["color_sig"],
                "A0": A0,
                "W0": W0,
                "dx": 0.0,
                "dy": 0.0,
                "cur_alpha": lyr["alpha"].copy(),
            })

        # Static union of learned immovable barrier masks (`admittance < 0.08`):
        barrier_field = np.zeros((H, W), dtype=np.float32)
        for sl in spec_layers:
            if sl["role"] == "WORLD" and sl["admittance"] < 0.08:
                barrier_field = np.maximum(barrier_field, sl["cur_alpha"])

        imagined_frames: list[np.ndarray] = []
        contact_hops_triggered = 0

        for u_raw in u_seq:
            u_safe, _ = self.safe_motor_command(np.asarray(u_raw, dtype=np.float32), forbidden_zone=False)
            dh = J_h @ u_safe.astype(np.float64)
            step_dx = [0.0] * len(spec_layers)
            step_dy = [0.0] * len(spec_layers)

            self_idx = next((i for i, s in enumerate(spec_layers) if s["role"] == "SELF"), -1)
            if self_idx >= 0 and float(np.hypot(dh[0], dh[1])) > 1e-4:
                cand_dx = spec_layers[self_idx]["dx"] + float(dh[0])
                cand_dy = spec_layers[self_idx]["dy"] + float(dh[1])
                ph_try = np.exp(-1j * (kx * cand_dx + ky * cand_dy))
                a_try = np.clip(np.fft.irfft2(spec_layers[self_idx]["A0"] * ph_try, s=(H, W)), 0.0, 1.0)

                # Check if `SELF` collides with an immovable barrier mask (`sliding along free tangent if so!`):
                if float(np.sum(a_try * barrier_field)) > 1.2:
                    # Try X-only slide vs Y-only slide in wave space:
                    ph_x = np.exp(-1j * (kx * cand_dx + ky * spec_layers[self_idx]["dy"]))
                    ax_try = np.clip(np.fft.irfft2(spec_layers[self_idx]["A0"] * ph_x, s=(H, W)), 0.0, 1.0)
                    ph_y = np.exp(-1j * (kx * spec_layers[self_idx]["dx"] + ky * cand_dy))
                    ay_try = np.clip(np.fft.irfft2(spec_layers[self_idx]["A0"] * ph_y, s=(H, W)), 0.0, 1.0)
                    if float(np.sum(ax_try * barrier_field)) <= 1.2:
                        step_dx[self_idx] = float(dh[0])
                    elif float(np.sum(ay_try * barrier_field)) <= 1.2:
                        step_dy[self_idx] = float(dh[1])
                else:
                    step_dx[self_idx] = float(dh[0])
                    step_dy[self_idx] = float(dh[1])

                # Propagate multi-hop wave-mask contact momentum (`SELF -> Layer m -> Layer n -> ...`):
                active_movers = [self_idx] if (abs(step_dx[self_idx]) + abs(step_dy[self_idx]) > 1e-4) else []
                visited_m = {self_idx}
                while active_movers:
                    src_i = active_movers.pop(0)
                    ndx = spec_layers[src_i]["dx"] + step_dx[src_i]
                    ndy = spec_layers[src_i]["dy"] + step_dy[src_i]
                    ph_aura = np.exp(-1j * (kx * ndx + ky * ndy)) * aura_kern
                    aura_src = np.clip(np.fft.irfft2(spec_layers[src_i]["A0"] * ph_aura, s=(H, W)), 0.0, 1.5)
                    for tgt_j, tgt in enumerate(spec_layers):
                        if tgt_j in visited_m or tgt["role"] != "WORLD":
                            continue
                        overlap = float(np.sum(aura_src * tgt["cur_alpha"]))
                        if overlap > 1.1:
                            visited_m.add(tgt_j)
                            if tgt["admittance"] >= 0.08:
                                step_dx[tgt_j] = tgt["admittance"] * step_dx[src_i]
                                step_dy[tgt_j] = tgt["admittance"] * step_dy[src_i]
                                contact_hops_triggered += 1
                                active_movers.append(tgt_j)

            # Commit phase shifts for all moved wavepackets:
            for idx_s, sl in enumerate(spec_layers):
                if abs(step_dx[idx_s]) + abs(step_dy[idx_s]) > 1e-5:
                    sl["dx"] += step_dx[idx_s]
                    sl["dy"] += step_dy[idx_s]
                    ph = np.exp(-1j * (kx * sl["dx"] + ky * sl["dy"]))
                    sl["cur_alpha"] = np.clip(np.fft.irfft2(sl["A0"] * ph, s=(H, W)), 0.0, 1.0)

            if render_all_frames:
                imagined_frames.append(self._composite_imagined_frame(spec_layers, bg, kx, ky))

        final_rgb = imagined_frames[-1] if render_all_frames and imagined_frames else self._composite_imagined_frame(spec_layers, bg, kx, ky)
        # Terminal world-only spectrum (`excluding SELF`) for `1/f` Oli goal evaluation:
        world_alpha_sum = np.zeros((H, W, 3), dtype=np.float32)
        for sl in spec_layers:
            if sl["role"] == "WORLD":
                ph = np.exp(-1j * (kx * sl["dx"] + ky * sl["dy"]))
                w_sh = np.fft.irfft2(sl["W0"] * ph[:, :, None], s=(H, W), axes=(0, 1))
                world_alpha_sum += np.clip(w_sh, 0.0, 255.0)
        return {
            "final_imagined_rgb": final_rgb,
            "imagined_frames": imagined_frames,
            "world_rgb_field": world_alpha_sum,
            "spec_layers": spec_layers,
            "contact_hops_triggered": contact_hops_triggered,
            "oli_1f_weight": oli_1f,
        }

    @staticmethod
    def _composite_imagined_frame(spec_layers: list[dict], bg: np.ndarray, kx: np.ndarray, ky: np.ndarray) -> np.ndarray:
        H, W = bg.shape[:2]
        tot_a = np.zeros((H, W, 1), dtype=np.float32)
        tot_w = np.zeros((H, W, 3), dtype=np.float32)
        for sl in spec_layers:
            ph = np.exp(-1j * (kx * sl["dx"] + ky * sl["dy"]))
            a_s = sl["cur_alpha"][:, :, None]
            w_s = np.clip(np.fft.irfft2(sl["W0"] * ph[:, :, None], s=(H, W), axes=(0, 1)), 0.0, 255.0)
            tot_a += a_s
            tot_w += w_s
        bg_weight = np.clip(1.0 - tot_a, 0.0, 1.0)
        return np.clip(bg_weight * bg + tot_w, 0.0, 255.0).astype(np.uint8)

    def observe_wave_transition_admittance(
        self,
        rgb_prev: np.ndarray,
        u_applied: np.ndarray,
        rgb_next: np.ndarray,
        bg_rgb: np.ndarray,
    ) -> list[dict]:
        """
        Learns wavepacket admittance `gain in [0, 1]` directly from consecutive raw frames `(I_t, u_t, I_{t+1})`
        via 2D Fourier Phase Correlation (`0` object IDs, `0` coordinate labels!):
          - Discovers on the VERY FIRST touch whether a world wavepacket is an immovable wall (`gain -> 0.0`),
            a heavy/damped block (`gain ~ 0.3..0.6`), or a free rigid body (`gain ~ 0.9..1.0`)!
        """
        H, W = bg_rgb.shape[:2]
        kx, ky, aura_kern, _ = self._build_rfft2_grids(H, W)
        lyrs_prev = self.decompose_wavepacket_layers(rgb_prev, bg_rgb)
        lyrs_next = self.decompose_wavepacket_layers(rgb_next, bg_rgb)
        dh_cmd = self.J_hand.astype(np.float64) @ np.asarray(u_applied, dtype=np.float64)
        cmd_mag = float(np.hypot(dh_cmd[0], dh_cmd[1]))
        if cmd_mag < 0.35:
            return []

        self_prev = next((l for l in lyrs_prev if l["role"] == "SELF"), None)
        if self_prev is None:
            return []

        # Shifted contact aura of `SELF` (plus any already-moving intermediate tool):
        ph_cmd = np.exp(-1j * (kx * dh_cmd[0] + ky * dh_cmd[1])) * aura_kern
        self_aura = np.clip(np.fft.irfft2(np.fft.rfft2(self_prev["alpha"]) * ph_cmd, s=(H, W)), 0.0, 1.5)

        updates = []
        for lp in lyrs_prev:
            if lp["role"] != "WORLD":
                continue
            ov = float(np.sum(self_aura * lp["alpha"]))
            if ov <= 1.1:
                continue
            # Find matching chromatic wavepacket in `rgb_next`:
            ln = min(
                (l for l in lyrs_next if l["role"] == "WORLD"),
                key=lambda l: float(np.linalg.norm(l["color_sig"] - lp["color_sig"])),
                default=None,
            )
            if ln is None or float(np.linalg.norm(ln["color_sig"] - lp["color_sig"])) > 28.0:
                continue
            # Occlusion-Invariant Rigid Translation Law:
            # Partial occlusion or un-occlusion (by SELF or by an overhead stick!) only alters ONE side or interior pixels;
            # true rigid body translation shifts BOTH opposite exterior bounds (`min` and `max`) in the SAME direction!
            y1, x1 = np.where(lp["mask_bool"])
            y2, x2 = np.where(ln["mask_bool"])
            dxmin = float(x2.min() - x1.min())
            dxmax = float(x2.max() - x1.max())
            dymin = float(y2.min() - y1.min())
            dymax = float(y2.max() - y1.max())
            dx_rig = 0.5 * (dxmin + dxmax) if (dxmin * dxmax > 0.0) else 0.0
            dy_rig = 0.5 * (dymin + dymax) if (dymin * dymax > 0.0) else 0.0
            ratio = float(np.clip(np.hypot(dx_rig, dy_rig) / max(cmd_mag, 1e-5), 0.0, 1.15))

            adm_e = lp["adm_entry"]
            adm_e["touches"] += 1
            lr = 1.0 if adm_e["touches"] == 1 else 0.35
            adm_e["gain"] = round(float((1.0 - lr) * adm_e["gain"] + lr * ratio), 4)
            updates.append({"color_sig": adm_e["color_sig"], "measured_ratio": round(ratio, 3), "updated_gain": adm_e["gain"]})
        return updates

    def plan_step_via_wave_imagination(
        self,
        rgb_curr: np.ndarray,
        rgb_goal: np.ndarray,
        bg_rgb: np.ndarray,
        horizon: int = 8,
        n_candidates: int = 24,
        rng: np.random.Generator | None = None,
    ) -> dict:
        """
        Chooses continuous motor command `u_next` strictly by imagining `H`-step `rfft2` wave-field futures
        and minimizing `1/f` Laplacian `k`-space distance to `rgb_goal` (`0` words, `0` coordinate dicts!):
          - Naturally handles pre-contact approach, sliding around learned `gain < 0.08` barriers, AND grabbing
            movable bridge wavepackets when direct contact with the target wavepacket is blocked by a barrier!
        """
        if rng is None:
            rng = np.random.default_rng(109)
        # Track short-term `SELF` centroid history to detect saddle-point stalls behind unknown walls:
        if not hasattr(self, "_imag_self_hist"):
            self._imag_self_hist = []

        bg = np.asarray(bg_rgb, dtype=np.float32)
        H, W = bg.shape[:2]
        # Downsample planning fields to `64x64` with `Image.NEAREST` so chromatic signatures stay 100% pure (`0` blended edge halos!)
        scale_p = 0.5 if H >= 128 else 1.0
        Hp, Wp = max(32, int(round(H * scale_p))), max(32, int(round(W * scale_p)))
        bg_p = np.asarray(Image.fromarray(bg.astype(np.uint8)).resize((Wp, Hp), Image.NEAREST), dtype=np.float32) if scale_p < 1.0 else bg
        curr_p = np.asarray(Image.fromarray(rgb_curr.astype(np.uint8)).resize((Wp, Hp), Image.NEAREST), dtype=np.uint8) if scale_p < 1.0 else rgb_curr
        goal_p = np.asarray(Image.fromarray(rgb_goal.astype(np.uint8)).resize((Wp, Hp), Image.NEAREST), dtype=np.uint8) if scale_p < 1.0 else rgb_goal

        kx, ky, aura_kern, oli_1f = self._build_rfft2_grids(Hp, Wp)
        goal_layers = self.decompose_wavepacket_layers(goal_p, bg_p)
        goal_world = np.zeros((Hp, Wp, 3), dtype=np.float32)
        for gl in goal_layers:
            if gl["role"] == "WORLD":
                goal_world += gl["wave_rgb"]
        Z_goal = np.fft.rfft2(goal_world, axes=(0, 1))

        curr_layers = self.decompose_wavepacket_layers(curr_p, bg_p)
        self_curr = next((cl for cl in curr_layers if cl["role"] == "SELF"), None)
        r_self_p = float(np.sqrt(np.sum(self_curr["mask_bool"]) / np.pi)) if self_curr is not None else 3.2

        barrier_p = np.zeros((Hp, Wp), dtype=np.float32)
        bridge_p = np.zeros((Hp, Wp), dtype=np.float32)
        puck_body_avoid = np.zeros((Hp, Wp), dtype=bool)
        displaced_src = np.zeros((Hp, Wp), dtype=np.float32)

        # Collect all displaced world wavepackets; focus `SELF`'s single effector on ONE unfinished wavepacket at a time!
        has_known_barrier = any(cl["role"] == "WORLD" and cl["admittance"] < 0.08 for cl in curr_layers)
        unaligned_candidates = []
        docked_world_masks = np.zeros((Hp, Wp), dtype=bool)
        for cl in curr_layers:
            if cl["role"] != "WORLD":
                continue
            if cl["admittance"] < 0.08:
                barrier_p = np.maximum(barrier_p, cl["alpha"])
            else:
                g_match = next(
                    (g for g in goal_layers if g["role"] == "WORLD" and float(np.linalg.norm(g["color_sig"] - cl["color_sig"])) < 26.0),
                    None,
                )
                if g_match is not None:
                    ys_c, xs_c = np.where(cl["mask_bool"])
                    ys_g, xs_g = np.where(g_match["mask_bool"])
                    c_dist = float(np.hypot(np.mean(xs_g) - np.mean(xs_c), np.mean(ys_g) - np.mean(ys_c))) if (len(ys_c) > 0 and len(ys_g) > 0) else 0.0
                    if c_dist > 3.2:
                        unaligned_candidates.append((cl, g_match, xs_c, ys_c, xs_g, ys_g, c_dist))
                    elif has_known_barrier:
                        bridge_p = np.maximum(bridge_p, cl["alpha"])
                    else:
                        docked_world_masks |= cl["mask_bool"]
                else:
                    bridge_p = np.maximum(bridge_p, cl["alpha"])

        any_unaligned_approach = False
        if not hasattr(self, "_committed_target_sig"):
            self._committed_target_sig = None

        if unaligned_candidates:
            # Stage-11 Sticky Effector Commitment Hysteresis (`prevents 1-hand mid-push chatter across multiple pucks!`):
            chosen_idx = None
            if self._committed_target_sig is not None:
                for idx_u, item in enumerate(unaligned_candidates):
                    if float(np.linalg.norm(item[0]["color_sig"] - self._committed_target_sig)) < 26.0:
                        chosen_idx = idx_u
                        break
            if chosen_idx is None:
                unaligned_candidates.sort(key=lambda item: -item[6])
                chosen_idx = 0
                self._committed_target_sig = unaligned_candidates[0][0]["color_sig"].copy()

            cl, g_match, xs_c, ys_c, xs_g, ys_g, _ = unaligned_candidates[chosen_idx]
            # Treat OTHER waiting displaced wavepackets AND already-docked goal wavepackets as obstacles so `SELF` never scatters them!
            for idx_u, (other_cl, *_) in enumerate(unaligned_candidates):
                if idx_u != chosen_idx:
                    puck_body_avoid |= other_cl["mask_bool"]
            puck_body_avoid |= docked_world_masks
        else:
            self._committed_target_sig = None

        in_push_phase = False
        if unaligned_candidates:
            vx = float(np.mean(xs_g) - np.mean(xs_c))
            vy = float(np.mean(ys_g) - np.mean(ys_c))
            vn = max(float(np.hypot(vx, vy)), 1e-4)
            r_obj_p = float(np.sqrt(len(ys_c) / np.pi))
            cx_o, cy_o = float(np.mean(xs_c)), float(np.mean(ys_c))
            already_behind = False
            if self_curr is not None:
                ys_s, xs_s = np.where(self_curr["mask_bool"])
                if len(ys_s) > 0:
                    sx_o, sy_o = float(np.mean(xs_s)) - cx_o, float(np.mean(ys_s)) - cy_o
                    dist_so = max(float(np.hypot(sx_o, sy_o)), 1e-4)
                    proj_along = (sx_o * vx + sy_o * vy) / (vn * dist_so)
                    if proj_along < -0.74 and dist_so <= (r_obj_p + r_self_p + 4.0):
                        already_behind = True

            if already_behind:
                in_push_phase = True
                displaced_src = np.maximum(displaced_src, g_match["alpha"])
            else:
                any_unaligned_approach = True
                standoff = r_obj_p + r_self_p + 1.4
                px_push = int(np.clip(round(cx_o - standoff * vx / vn), 2, Wp - 3))
                py_push = int(np.clip(round(cy_o - standoff * vy / vn), 2, Hp - 3))
                displaced_src[py_push, px_push] = 1.0
                puck_body_avoid |= cl["mask_bool"]

        from scipy.ndimage import binary_dilation
        opaque = ((barrier_p > 0.35) & (~(bridge_p > 0.35))) | puck_body_avoid
        opaque_pad = binary_dilation(opaque, structure=np.ones((5, 5), dtype=bool))
        # Ensure the push-pocket source itself stays open & luminous:
        opaque_pad[displaced_src > 0.1] = False
        conductivity = np.where(opaque_pad, 0.0, 1.0).astype(np.float32)
        conductivity = np.maximum(conductivity, (bridge_p > 0.25).astype(np.float32))

        U_wave = displaced_src.copy()
        for _ in range(48):
            U_wave = np.maximum(displaced_src, conductivity * gaussian_filter(U_wave, sigma=1.1))
        # Varadhan Log-Wavefront Transform: turns exponentially tiny diffracted tails behind walls into
        # a uniform-slope geodesic potential `V_geo` everywhere in the shadow of obstacles!
        V_geo = np.log(U_wave + 1e-18)
        V_geo = (V_geo - float(np.min(V_geo))) / max(float(np.max(V_geo) - np.min(V_geo)), 1e-6)

        J_h = self.J_hand.astype(np.float64)
        J_h_pinv = np.linalg.pinv(J_h)
        max_step = max(float(np.linalg.norm(J_h, ord=2)) * 0.85, 1.0)

        # Precompute `64x64` spectral layers ONCE across all candidate splines:
        base_specs = []
        for lyr in curr_layers:
            A0 = np.fft.rfft2(lyr["alpha"])
            W0 = np.fft.rfft2(lyr["wave_rgb"], axes=(0, 1))
            touches = int(lyr.get("adm_entry", {}).get("touches", 1)) if lyr["role"] == "WORLD" else 1
            base_specs.append((lyr["role"], lyr["admittance"], A0, W0, lyr["alpha"], touches))

        best_cost = 1e18
        best_u0 = np.zeros(self.n_wires, dtype=np.float32)
        base_world_cost = float(np.sum((np.abs(np.sum([b[3] for b in base_specs if b[0] == "WORLD"], axis=0) - Z_goal) ** 2) * oli_1f[:, :, None])) / float(Hp * Wp * 255.0 + 1e-6)

        angles_1 = np.linspace(0.0, 2.0 * np.pi, n_candidates, endpoint=False)
        for c_i in range(n_candidates):
            a1 = float(angles_1[c_i])
            a2 = a1 + float(rng.choice([-1.2, -0.5, 0.0, 0.5, 1.2]))
            v1 = np.array([np.cos(a1), np.sin(a1)]) * max_step
            v2 = np.array([np.cos(a2), np.sin(a2)]) * max_step
            u1 = (J_h_pinv @ v1).astype(np.float32)
            u2 = (J_h_pinv @ v2).astype(np.float32)
            half = horizon // 2

            dxs = [0.0] * len(base_specs)
            dys = [0.0] * len(base_specs)
            cur_as = [b[4].copy() for b in base_specs]
            self_i = next((i for i, b in enumerate(base_specs) if b[0] == "SELF"), -1)

            for st_k in range(horizon):
                u_try = u1 if st_k < half else u2
                u_s, _ = self.safe_motor_command(u_try, forbidden_zone=False)
                dh = (J_h @ u_s.astype(np.float64)) * scale_p
                sdx = [0.0] * len(base_specs)
                sdy = [0.0] * len(base_specs)
                if self_i >= 0:
                    cdx, cdy = dxs[self_i] + float(dh[0]), dys[self_i] + float(dh[1])
                    a_t = np.clip(np.fft.irfft2(base_specs[self_i][2] * np.exp(-1j * (kx * cdx + ky * cdy)), s=(Hp, Wp)), 0.0, 1.0)
                    if float(np.sum(a_t * barrier_p)) > 0.35:
                        ax_t = np.clip(np.fft.irfft2(base_specs[self_i][2] * np.exp(-1j * (kx * cdx + ky * dys[self_i])), s=(Hp, Wp)), 0.0, 1.0)
                        ay_t = np.clip(np.fft.irfft2(base_specs[self_i][2] * np.exp(-1j * (kx * dxs[self_i] + ky * cdy)), s=(Hp, Wp)), 0.0, 1.0)
                        if float(np.sum(ax_t * barrier_p)) <= 0.35:
                            sdx[self_i] = float(dh[0])
                        elif float(np.sum(ay_t * barrier_p)) <= 0.35:
                            sdy[self_i] = float(dh[1])
                    else:
                        sdx[self_i], sdy[self_i] = float(dh[0]), float(dh[1])

                    movers = [self_i] if (abs(sdx[self_i]) + abs(sdy[self_i]) > 1e-4) else []
                    vis_m = {self_i}
                    while movers:
                        si = movers.pop(0)
                        aura = np.clip(
                            np.fft.irfft2(base_specs[si][2] * np.exp(-1j * (kx * (dxs[si] + sdx[si]) + ky * (dys[si] + sdy[si]))) * aura_kern, s=(Hp, Wp)),
                            0.0, 1.5,
                        )
                        for tj, tb in enumerate(base_specs):
                            if tj in vis_m or tb[0] != "WORLD":
                                continue
                            if float(np.sum(aura * cur_as[tj])) > 0.35:
                                vis_m.add(tj)
                                if tb[1] >= 0.08:
                                    sdx[tj] = tb[1] * sdx[si]
                                    sdy[tj] = tb[1] * sdy[si]
                                    movers.append(tj)

                for ix in range(len(base_specs)):
                    if abs(sdx[ix]) + abs(sdy[ix]) > 1e-5:
                        dxs[ix] += sdx[ix]
                        dys[ix] += sdy[ix]
                        cur_as[ix] = np.clip(np.fft.irfft2(base_specs[ix][2] * np.exp(-1j * (kx * dxs[ix] + ky * dys[ix])), s=(Hp, Wp)), 0.0, 1.0)

            Z_pred_world = np.zeros_like(Z_goal)
            for ix, b in enumerate(base_specs):
                if b[0] == "WORLD":
                    # Do NOT penalize hypothetical motion of an NEVER-TOUCHED (`touches == 0`) obstacle so `SELF` isn't afraid to touch & test it!
                    if b[5] == 0 and abs(dxs[ix]) + abs(dys[ix]) > 0:
                        Z_pred_world += b[3]
                    else:
                        Z_pred_world += b[3] * np.exp(-1j * (kx * dxs[ix] + ky * dys[ix]))[:, :, None]

            world_delta = (float(np.sum((np.abs(Z_pred_world - Z_goal) ** 2) * oli_1f[:, :, None])) / float(Hp * Wp * 255.0 + 1e-6)) - base_world_cost
            if self_i >= 0:
                self_pot = float(np.sum(cur_as[self_i] * V_geo)) / max(float(np.sum(cur_as[self_i])), 1.0)
            else:
                self_pot = 0.0

            # During pre-alignment `180 deg` hook (`any_unaligned_approach` without bridge barrier), follow pure `V_geo`
            # into the rear push-pocket without premature diagonal side-swipes (`and penalize hitting `puck_body_avoid`!):
            if any_unaligned_approach and float(np.max(barrier_p)) < 0.35:
                premature_hit = float(np.sum(cur_as[self_i] * puck_body_avoid)) if self_i >= 0 else 0.0
                tot_cost = 12.0 * premature_hit - 24.0 * self_pot
            elif in_push_phase:
                # Pure `world_delta` during active contact push so `SELF` never bowls the puck past `Z_goal` to stand on its seat!
                tot_cost = world_delta
            else:
                tot_cost = world_delta - 24.0 * self_pot
            if tot_cost < best_cost:
                best_cost = tot_cost
                best_u0 = u1

        u_safe, status = self.safe_motor_command(best_u0, forbidden_zone=False)
        return {
            "u_cmd": u_safe,
            "motor_status": status,
            "imagined_cost": round(best_cost, 4),
        }

    # ------------------------------------------------------------------
    # 11. Stage 8 (Cycle 10): C11 `1 kHz` Mechanical Admittance `Y(w)` & Resonant Pumping (`0` Words)
    # ------------------------------------------------------------------
    def probe_mechanical_impedance_c11(self, mech_body, slot_id: int, wave_sig: list[float] | None = None) -> dict:
        """
        Touches a physical body (even when 4 bodies look 100.0% visually identical in RGB!)
        using `SeedSpine`'s native C11 `32`-rotor `1 kHz` proprioceptive admittance bank:
          1. Ramp Probe (`0 -> 0.95` over `800 ms`): discovers breakaway static friction `stiction_u`.
          2. Broadband Chirp Probe (`0.4 -> 11.0 Hz` over `3,000 ms` at `1 kHz`): streams `(force, vel)`
             directly into C11 `seed_spine_step_mech_block` and reads `Y_re(w_r) + i Y_im(w_r)`!
        """
        self.lib.seed_spine_reset_mech_rotors(self.ptr)
        J_h = self.J_hand.astype(np.float64)
        J_h_pinv = np.linalg.pinv(J_h)
        # Unit motor direction along +X hand axis (scaled so max_u = 1.0 obeys C11 safety reflex!):
        u_unit = (J_h_pinv @ np.array([1.0, 0.0])).astype(np.float32)
        u_unit = u_unit / max(float(np.max(np.abs(u_unit))), 1e-6)

        # Phase 1: 800 ms gentle force ramp (`1 kHz`) to feel breakaway stiction threshold
        mech_body.reset()
        stiction_u = 1.05
        for ms in range(800):
            amp = 0.98 * (ms / 800.0)
            u_safe, _ = self.safe_motor_command(u_unit * amp, forbidden_zone=False)
            eff_scalar = float(np.max(np.abs(u_safe))) * (1.0 if amp >= 0 else -1.0)
            _, vel = mech_body.step_1khz(eff_scalar)
            if abs(vel) > 0.015 and stiction_u > 1.0:
                stiction_u = round(float(amp), 4)

        # Phase 2: 3,200 ms logarithmic proprioceptive chirp (`0.45 -> 10.5 Hz` at `1 kHz`)
        mech_body.reset()
        n_chirp = 3200
        t_sec = np.arange(n_chirp, dtype=np.float64) / 1000.0
        f0, f1, T_c = 0.45, 10.5, 3.2
        k_exp = (f1 / f0) ** (1.0 / T_c)
        phase_chirp = 2.0 * np.pi * f0 * ((k_exp ** t_sec - 1.0) / np.log(k_exp))
        # Use probe amplitude above breakaway if movable, capped safely at 0.85:
        probe_amp = min(0.85, max(0.42, stiction_u + 0.15)) if stiction_u <= 0.95 else 0.75

        f_buf = np.zeros(n_chirp, dtype=np.float32)
        v_buf = np.zeros(n_chirp, dtype=np.float32)
        for i in range(n_chirp):
            cmd_scalar = float(probe_amp * np.sin(phase_chirp[i]))
            u_safe, _ = self.safe_motor_command(u_unit * cmd_scalar, forbidden_zone=False)
            applied = float(np.max(np.abs(u_safe))) * (1.0 if cmd_scalar >= 0 else -1.0)
            _, vel = mech_body.step_1khz(applied)
            f_buf[i] = applied
            v_buf[i] = float(vel)

        self.lib.seed_spine_step_mech_block(
            self.ptr,
            f_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            v_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            n_chirp,
        )
        y_re = np.zeros(32, dtype=np.float32)
        y_im = np.zeros(32, dtype=np.float32)
        freqs = np.zeros(32, dtype=np.float32)
        self.lib.seed_spine_get_mech_admittance(
            self.ptr,
            y_re.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            y_im.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            freqs.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )

        peak_idx = int(np.argmax(y_re))
        peak_y_re = float(y_re[peak_idx])
        low_y_re = float(np.mean(y_re[:3])) + 1e-6
        resonance_prominence = peak_y_re / max(low_y_re, 1e-5)
        is_resonant = bool(peak_idx >= 3 and peak_y_re > 0.02 and resonance_prominence > 2.2)

        entry = {
            "slot_id": int(slot_id),
            "wave_sig": [round(float(x), 4) for x in wave_sig[:8]] if wave_sig is not None else None,
            "stiction_u": float(stiction_u),
            "res_rotor_idx": int(peak_idx),
            "res_freq_hz": round(float(freqs[peak_idx]), 3),
            "peak_y_re": round(peak_y_re, 5),
            "low_freq_y_re": round(float(y_re[0]), 5),
            "resonance_prominence": round(float(resonance_prominence), 3),
            "is_resonant_oscillator": is_resonant,
        }
        self.mech_impedance_memory = [e for e in self.mech_impedance_memory if e.get("slot_id") != int(slot_id)]
        self.mech_impedance_memory.append(entry)
        return entry

    def drive_body_via_c11_impedance(
        self,
        mech_body,
        slot_id: int,
        target_disp: float,
        duration_ms: int = 4000,
    ) -> dict:
        """
        Drives `mech_body` toward `target_disp` strictly within Stage-0's `|u| <= 1.0` C11 safety limit
        using ONLY the continuous proprioceptive admittance profile learned in `mech_impedance_memory`:
          - If immovable (`peak_y_re < 1e-4`), expends `0` wasted motor energy (`IMMOVABLE_ABORT`).
          - If resonant (`is_resonant_oscillator == True`) and static shove stalls short of `target_disp`,
            locks `u(t)` at `1 kHz` directly to `seed_spine_get_mech_phase_drive(ptr, res_rotor_idx)` (`0 deg`
            velocity-phase resonant energy pumping!!).
          - Otherwise scales continuous proportional effort seamlessly above `stiction_u`!
        """
        prof = next((e for e in self.mech_impedance_memory if e.get("slot_id") == int(slot_id)), None)
        if prof is not None and prof["peak_y_re"] < 1e-4 and prof["stiction_u"] > 1.0:
            return {"mode_used": "IMMOVABLE_CONSERVE_ENERGY", "max_abs_disp": 0.0, "reached_target": False, "mean_effort": 0.0}

        J_h = self.J_hand.astype(np.float64)
        u_unit = (np.linalg.pinv(J_h) @ np.array([1.0, 0.0])).astype(np.float32)
        u_unit = u_unit / max(float(np.max(np.abs(u_unit))), 1e-6)

        mech_body.reset()
        self.lib.seed_spine_reset_mech_rotors(self.ptr)
        r_idx = int(prof["res_rotor_idx"]) if prof is not None else 10
        use_res_pump = bool(prof is not None and prof["is_resonant_oscillator"])

        max_disp = 0.0
        reached = False
        efforts = []
        f_one = np.zeros(1, dtype=np.float32)
        v_one = np.zeros(1, dtype=np.float32)

        for ms in range(duration_ms):
            if use_res_pump:
                # Seed initial kick for first 60 ms, then lock 100% to live C11 rotor velocity phase!
                if ms < 60:
                    raw_s = 0.95
                else:
                    ph_cos = float(self.lib.seed_spine_get_mech_phase_drive(self.ptr, r_idx))
                    raw_s = float(np.clip(1.8 * ph_cos, -1.0, 1.0))
            else:
                err = target_disp - mech_body.x
                stick_boost = float(prof["stiction_u"] + 0.08) if (prof is not None and prof["stiction_u"] < 1.0 and abs(err) > 0.01) else 0.0
                mag = min(1.0, stick_boost + 3.2 * abs(err))
                raw_s = mag if err >= 0 else -mag

            u_safe, _ = self.safe_motor_command(u_unit * raw_s, forbidden_zone=False)
            applied = float(np.max(np.abs(u_safe))) * (1.0 if raw_s >= 0 else -1.0)
            efforts.append(abs(applied))
            pos, vel = mech_body.step_1khz(applied)
            f_one[0] = applied
            v_one[0] = float(vel)
            self.lib.seed_spine_step_mech_block(
                self.ptr,
                f_one.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                v_one.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                1,
            )
            max_disp = max(max_disp, abs(float(pos)))
            if abs(float(pos)) >= abs(target_disp):
                reached = True
                break

        return {
            "mode_used": "C11_ROTOR_PHASE_LOCKED_RESONANT_PUMP" if use_res_pump else "STICTION_COMPENSATED_GLIDE",
            "max_abs_disp": round(max_disp, 4),
            "final_pos": round(float(mech_body.x), 4),
            "reached_target": reached,
            "ms_elapsed": ms + 1,
            "mean_effort": round(float(np.mean(efforts)) if efforts else 0.0, 4),
            "max_effort_clamped_le_1": round(float(np.max(efforts)) if efforts else 0.0, 4),
        }

    # ------------------------------------------------------------------
    # 12. Stage 9 (Cycle 11): Non-Linguistic Third-Person Mirror Emulation (`0` Words)
    # ------------------------------------------------------------------
    def observe_third_person_demo_video(
        self,
        demo_frames_rgb: list[np.ndarray],
        bg_rgb: np.ndarray,
    ) -> dict:
        """
        Watches raw pixel video of an unfamiliar demonstrator (`different body shape, color, and entry angle!`)
        acting on passive world objects (`0` labels, `0` demonstrator action logs!):
          1. Identifies `OTHER_AGENT` strictly via Spontaneous Non-Contact Motion (`moving rigidly through open
             space while spatially separated from all other foreground masks!`).
          2. Strips `OTHER_AGENT` out of every frame (`replacing with `bg_rgb``) so `SELF` never chases a ghost
             demonstrator body (`Opus Trap #3`).
          3. Extracts sequential `WORLD` transformation keyframes (`capturing multi-object causal order!`).
        """
        from scipy.ndimage import binary_dilation

        bg = np.asarray(bg_rgb, dtype=np.uint8)
        stats_by_sig: list[dict] = []

        def _get_entry(col: np.ndarray) -> dict:
            for e in stats_by_sig:
                if float(np.linalg.norm(col - e["color"])) < 26.0:
                    return e
            ne = {"color": col.copy(), "noncontact_moves": 0, "contact_moves": 0, "total_disp": 0.0}
            stats_by_sig.append(ne)
            return ne

        struct_aura = np.ones((13, 13), dtype=bool)
        for t in range(len(demo_frames_rgb) - 1):
            l_cur = self.decompose_wavepacket_layers(demo_frames_rgb[t], bg)
            l_nxt = self.decompose_wavepacket_layers(demo_frames_rgb[t + 1], bg)
            for lc in l_cur:
                ln = min(
                    l_nxt,
                    key=lambda x: float(np.linalg.norm(x["color_sig"] - lc["color_sig"])),
                    default=None,
                )
                if ln is None or float(np.linalg.norm(ln["color_sig"] - lc["color_sig"])) > 26.0:
                    continue
                y1, x1 = np.where(lc["mask_bool"])
                y2, x2 = np.where(ln["mask_bool"])
                dxmin, dxmax = float(x2.min() - x1.min()), float(x2.max() - x1.max())
                dymin, dymax = float(y2.min() - y1.min()), float(y2.max() - y1.max())
                dx_r = 0.5 * (dxmin + dxmax) if (dxmin * dxmax > 0.0) else 0.0
                dy_r = 0.5 * (dymin + dymax) if (dymin * dymax > 0.0) else 0.0
                disp = float(np.hypot(dx_r, dy_r))
                if disp < 0.8:
                    continue

                # Was `lc` touching ANY other foreground wavepacket at frame `t` OR at impact frame `t+1`?
                aura_c = binary_dilation(lc["mask_bool"], structure=struct_aura)
                aura_n = binary_dilation(ln["mask_bool"], structure=struct_aura)
                touching_other = any(
                    (other is not lc) and bool(np.any(aura_c & other["mask_bool"]))
                    for other in l_cur
                ) or any(
                    (other_n is not ln) and bool(np.any(aura_n & other_n["mask_bool"]))
                    for other_n in l_nxt
                )
                ent = _get_entry(lc["color_sig"])
                ent["total_disp"] += disp
                if touching_other:
                    ent["contact_moves"] += 1
                else:
                    ent["noncontact_moves"] += 1

        other_agent_colors = [
            e["color"] for e in stats_by_sig
            if e["noncontact_moves"] >= 4 and e["noncontact_moves"] >= 0.4 * max(e["contact_moves"], 1)
        ]

        # Strip `OTHER_AGENT` from every frame to isolate pure `WORLD` state evolution:
        clean_world_frames: list[np.ndarray] = []
        for fr in demo_frames_rgb:
            arr = fr.copy()
            for oc in other_agent_colors:
                m_oa = np.linalg.norm(arr.astype(np.float32) - oc[None, None, :], axis=-1) < 34.0
                arr[m_oa] = bg[m_oa]
            clean_world_frames.append(arr)

        # Extract salient intermediate + terminal `WORLD` waypoints whenever world field shifts significantly:
        waypoints: list[np.ndarray] = []
        last_wp = clean_world_frames[0]
        for cf in clean_world_frames[1:]:
            diff = float(np.mean(np.abs(cf.astype(np.float32) - last_wp.astype(np.float32))))
            if diff > 0.85:
                waypoints.append(cf)
                last_wp = cf
        if not waypoints or float(np.mean(np.abs(clean_world_frames[-1].astype(np.float32) - waypoints[-1].astype(np.float32)))) > 0.15:
            waypoints.append(clean_world_frames[-1])

        return {
            "detected_other_agents": [[round(float(x), 1) for x in c] for c in other_agent_colors],
            "entity_agency_table": [
                {
                    "color_sig": [round(float(x), 1) for x in e["color"]],
                    "noncontact_moves": e["noncontact_moves"],
                    "contact_moves": e["contact_moves"],
                    "total_disp_px": round(e["total_disp"], 2),
                    "inferred_role": "OTHER_AGENT" if e["noncontact_moves"] >= 2 else "PASSIVE_WORLD",
                }
                for e in stats_by_sig
            ],
            "num_world_waypoints": len(waypoints),
            "terminal_world_goal_rgb": clean_world_frames[-1],
            "world_waypoints_rgb": waypoints,
        }

    # ------------------------------------------------------------------
    # 13. Stage 10 (Cycle 12): Autonomous Self-Play & Habituated Wake-REM Empowerment (`0` Tasks, `0` Words)
    # ------------------------------------------------------------------
    def select_self_play_focus(self, n_entities: int, use_habituation: bool = True) -> int:
        """
        Intrinsic Non-Linguistic Curiosity Selector (`Opus Trap #4` — Habituated Controllable Learning Progress):
          - Untouched entities (`visits == 0`) get peak initial curiosity (`10.0`).
          - Once touched, `Drive(m) = Controllability(m) * (LearningProgress_EMA(m) + 0.04 / visits(m))`
            when `use_habituation=True` (so `0`-control noisy spinners & immovable posts drop immediately,
            AND already-mastered easy gliders habituate so attention shifts to richer stiction/resonant/coupled modes!).
          - When `use_habituation=False` (raw empowerment control), `Drive(m) = Controllability(m)`!
        """
        best_id = 0
        best_drive = -1.0
        for eid in range(n_entities):
            key = str(eid)
            st = self.self_play_habituation.get(key)
            if st is None or st["visits"] == 0:
                drive = 10.0 - 0.01 * eid
            elif use_habituation:
                # 1. Untested full-force reserve: if only gentle poke (`max_tested_u < 0.85`) was tried so far,
                #    do NOT write off a heavy stiction block or stiff oscillator after 1 gentle tap!
                untested_force_bonus = 0.45 if float(st.get("max_tested_u", 0.0)) < 0.85 else 0.0
                # 2. Outcome habituation (`1 / (1 + 0.45 * visits)`): prevents ringing the same mastered bell forever!
                hab_decay = 1.0 / (1.0 + 0.45 * int(st["visits"]))
                drive = (float(st["controllability"]) * float(st["progress_ema"]) * hab_decay) + untested_force_bonus
            else:
                drive = float(st["controllability"])
            if drive > best_drive:
                best_drive = drive
                best_id = eid
        return best_id

    def execute_autonomous_self_play_bout(
        self,
        sandbox,
        entity_id: int,
        rng: np.random.Generator,
    ) -> dict:
        """
        Runs one autonomous non-linguistic interaction bout (`600 ms` at `1 kHz` proprioceptive + `16 kHz` acoustic C11 spine!):
          - Adapts its motor strategy automatically as its internal parameters for `entity_id` evolve:
              * Bout 1 (`visits == 0`): gentle exploratory poke (`|u| <= 0.35`).
              * Bout 2 (`if low motion despite non-zero micro-give, or unknown stiction`): broadband chirp + force ramp!
              * Subsequent bouts: if `is_resonant` discovered via C11 rotors, applies phase-locked C11 resonant pumping;
                if high `stiction_u`, applies stiction-breaking surge; otherwise tests causal `do(u)` vs `do(0)` predictability!
          - Updates `controllability`, `pred_gain`, `res_hz`, `acoustic_chime_energy`, and `progress_ema` (`|delta_theta|`)!
        """
        key = str(entity_id)
        st = self.self_play_habituation.setdefault(key, {
            "visits": 0,
            "max_tested_u": 0.0,
            "controllability": 0.5,
            "est_gain": 0.0,
            "est_stiction": 0.0,
            "est_res_hz": 0.0,
            "est_res_rotor": -1,
            "coupled_partner": -1,
            "chimes_triggered": 0,
            "progress_ema": 0.5,
        })

        J_h = self.J_hand.astype(np.float64)
        u_unit = (np.linalg.pinv(J_h) @ np.array([1.0, 0.0])).astype(np.float32)
        u_unit = u_unit / max(float(np.max(np.abs(u_unit))), 1e-6)

        sandbox.reset_entity(entity_id)
        self.lib.seed_spine_reset_mech_rotors(self.ptr)
        vis_n = int(st["visits"])

        f_trace = np.zeros(700, dtype=np.float32)
        v_trace = np.zeros(700, dtype=np.float32)
        zero_u_motion = []
        active_u_aligned = []
        secondary_motion = np.zeros(sandbox.n_entities, dtype=np.float64)
        acoustic_chime_peak = 0.0

        for ms in range(700):
            # First 100 ms: `do(u = 0)` passive observation window (`catches autonomous Noisy-TV spinners!`)
            if ms < 100:
                raw_s = 0.0
            elif vis_n == 0:
                # Gentle initial exploratory sinusoidal touch (`|u| <= 0.35`)
                raw_s = 0.35 * float(np.sin(2.0 * np.pi * 1.8 * (ms / 1000.0)))
            elif vis_n == 1 or (st["est_gain"] < 0.05 and vis_n == 2):
                # Escalate to force ramp + multi-frequency C11 chirp (`discovers high stiction & spring resonance!`)
                t_s = (ms - 100) / 600.0
                f_inst = 0.5 * ((18.0) ** t_s)
                amp = 0.25 + 0.72 * t_s
                raw_s = float(amp * np.sin(2.0 * np.pi * f_inst * t_s))
            elif st["est_res_rotor"] >= 0:
                # Phase-locked C11 resonant pumping!
                if ms < 160:
                    raw_s = 0.95
                else:
                    ph_c = float(self.lib.seed_spine_get_mech_phase_drive(self.ptr, int(st["est_res_rotor"])))
                    raw_s = float(np.clip(1.9 * ph_c, -1.0, 1.0))
            else:
                # Controlled stiction-compensated `do(u)` pulses
                amp = min(0.95, max(0.45, float(st["est_stiction"]) + 0.22))
                raw_s = amp if ((ms // 150) % 2 == 0) else -amp

            u_safe, _ = self.safe_motor_command(u_unit * raw_s, forbidden_zone=False)
            applied = float(np.max(np.abs(u_safe))) * (1.0 if raw_s >= 0 else -1.0)
            step_info = sandbox.step_1khz(entity_id, applied, rng=rng)
            vel = float(step_info["vel"])

            f_trace[ms] = applied
            v_trace[ms] = vel
            if st["est_res_rotor"] >= 0 and ms >= 100:
                self.lib.seed_spine_step_mech_block(
                    self.ptr,
                    f_trace[ms : ms + 1].ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    v_trace[ms : ms + 1].ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    1,
                )

            if ms < 100:
                zero_u_motion.append(abs(vel))
            elif abs(applied) > 0.15:
                active_u_aligned.append((vel * (1.0 if applied >= 0 else -1.0)) / abs(applied))
                for other_k, ov in step_info["other_vels"].items():
                    secondary_motion[other_k] += abs(ov)

            if step_info["chime_audio_16k"] is not None:
                aud_res = self.step_audio_wave(
                    np.zeros(len(step_info["chime_audio_16k"]), dtype=np.float32),
                    step_info["chime_audio_16k"],
                    adapt_lr=0.0,
                )
                acoustic_chime_peak = max(acoustic_chime_peak, float(np.max(aud_res["rotor_energy"])))
                st["chimes_triggered"] = int(st["chimes_triggered"]) + 1

        # Feed full bout through C11 `32`-rotor mechanical admittance bank if not already stepped sample-by-sample:
        if st["est_res_rotor"] < 0:
            self.lib.seed_spine_step_mech_block(
                self.ptr,
                f_trace[100:].ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                v_trace[100:].ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                600,
            )
        y_re = np.zeros(32, dtype=np.float32)
        y_im = np.zeros(32, dtype=np.float32)
        freqs = np.zeros(32, dtype=np.float32)
        self.lib.seed_spine_get_mech_admittance(
            self.ptr,
            y_re.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            y_im.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            freqs.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )

        spont_v = float(np.mean(zero_u_motion)) if zero_u_motion else 0.0
        causal_gain = max(0.0, float(np.mean(active_u_aligned))) if active_u_aligned else 0.0
        # Discount controllable score if entity moves randomly on its own (`spont_v >> causal_gain` -> Noisy Spinner!):
        raw_ctrl = causal_gain / (causal_gain + 3.0 * spont_v + 0.08) if (causal_gain > 0.008) else 0.0

        pk_i = int(np.argmax(y_re))
        pk_y = float(y_re[pk_i])
        lo_y = max(float(np.mean(np.abs(y_re[:3]))), 1e-5)
        # Veto autonomous thrashing (`spont_v >= 0.08` = Noisy-TV!) from false resonance credit:
        found_res = (spont_v < 0.08) and (pk_i >= 4 and pk_y > 0.02 and (pk_y / lo_y) > 2.2)

        old_vec = np.array([st["est_gain"], st["est_stiction"], st["est_res_hz"] / 5.0, float(st["coupled_partner"] >= 0)], dtype=np.float64)

        new_gain = 0.4 * st["est_gain"] + 0.6 * min(causal_gain, 3.0)
        moving_f = np.abs(f_trace[100:])[np.abs(v_trace[100:]) > 0.02]
        est_stick = float(np.min(moving_f)) if len(moving_f) > 0 else st["est_stiction"]
        new_stick = est_stick if st["visits"] <= 2 else (0.7 * st["est_stiction"] + 0.3 * est_stick)
        new_res_hz = float(freqs[pk_i]) if found_res else st["est_res_hz"]
        if found_res:
            st["est_res_rotor"] = pk_i
            raw_ctrl = max(raw_ctrl, 0.85)

        partner = int(np.argmax(secondary_motion)) if float(np.max(secondary_motion)) > 2.5 else st["coupled_partner"]
        st["coupled_partner"] = partner
        if partner >= 0:
            raw_ctrl = max(raw_ctrl, 0.80)

        new_vec = np.array([new_gain, new_stick, new_res_hz / 5.0, float(partner >= 0)], dtype=np.float64)
        param_delta = float(np.linalg.norm(new_vec - old_vec))
        if acoustic_chime_peak > 0.0 and st["chimes_triggered"] <= 2:
            param_delta += 0.65

        st["visits"] = vis_n + 1
        st["max_tested_u"] = round(max(float(st.get("max_tested_u", 0.0)), float(np.max(np.abs(f_trace)))), 4)
        st["controllability"] = round(float(0.35 * st["controllability"] + 0.65 * raw_ctrl) if vis_n > 0 else float(raw_ctrl), 4)
        st["est_gain"] = round(float(new_gain), 4)
        st["est_stiction"] = round(float(new_stick), 4)
        st["est_res_hz"] = round(float(new_res_hz), 3)
        st["progress_ema"] = round(float(0.45 * st["progress_ema"] + 0.55 * param_delta), 4)

        return {
            "entity_id": entity_id,
            "visit_num": st["visits"],
            "controllability": st["controllability"],
            "param_delta": round(param_delta, 4),
            "progress_ema": st["progress_ema"],
            "max_disp": round(float(step_info["max_disp"]), 4),
            "chime_triggered": bool(acoustic_chime_peak > 0.0),
        }


# ==============================================================================
# STAGE 2: MODULAR 3D BILINEAR TRANSITION CAVITIES + HANKEL POMDP SPLITTER
# ==============================================================================
class Modular3DCavity:
    """
    A bounded-rank (`r <= r_max = 32`) modular world cavity holding:
      - Sensory wave prototypes `obs_protos[o_id]` (matched by cosine coherence >= 0.88),
      - Internal states `s_id` (initially 1-to-1 with `o_id`, split on-demand into `(o_id, history_branch)`
        ONLY when Jeffreys-smoothed conditional entropy drop > 0.40 bits AND G-test p < 0.01!),
      - Action-indexed 3D Bilinear Transition Tensor `counts[a, s_next, s_curr]` -> `W[a, s_next, s_curr]`,
      - Relational 2-step & 3-step closure (`W_ab = W_b @ W_a`) for non-commutative prediction (`AB != BA`)!
    """
    def __init__(self, cavity_id: int, n_actions: int, r_max: int = 32):
        self.cavity_id = cavity_id
        self.n_actions = n_actions
        self.r_max = r_max
        self.obs_dim: int | None = None
        self.obs_protos: list[np.ndarray] = []
        # Optional REM-crystallized SVD subspace (`U_rem`: `obs_dim x k_rem`, `rem_protos`: `n_obs x k_rem`)
        self.U_rem: np.ndarray | None = None
        self.rem_protos: np.ndarray | None = None
        # Map `obs_id -> list of internal state_ids` (1 if Markov, >=2 if split by Hankel history!)
        self.obs_to_states: dict[int, list[int]] = {}
        self.state_to_obs: dict[int, int] = {}
        # Split routing table: `(obs_id, prev_sid, prev_action) -> internal state_id`
        self.hankel_router: dict[tuple[int, int, int], int] = {}
        # Raw transition history per `(s_id, action)`: list of `(prev_sid, prev_act, next_obs)`
        self.history_log: dict[tuple[int, int], list[tuple[int, int, int]]] = {}
        self.counts = np.zeros((n_actions, r_max, r_max), dtype=np.float64)
        self.n_states = 0
        # Stage-5 (Cycle 7) Temporal-Slowness 3D Object Eigenmode Graph:
        self.temporal_adj: dict[tuple[int, int], float] = {}
        self.eigenmode_of_obs: dict[int, int] = {}
        self.eigenmode_wav_cep: dict[int, np.ndarray] = {}
        self.obs_holo_thumb: dict[int, np.ndarray] = {}
        self.eigenmode_holo_thumb: dict[int, np.ndarray] = {}

    @property
    def num_views(self) -> int:
        if self.obs_protos:
            return len(self.obs_protos)
        if self.rem_protos is not None:
            return len(self.rem_protos)
        return 0

    @property
    def is_near_rank_wall(self) -> bool:
        return self.n_states >= int(0.85 * self.r_max)

    def max_obs_coherence(self, vec: np.ndarray) -> tuple[float, int]:
        if self.U_rem is not None and self.rem_protos is not None and len(self.rem_protos) > 0:
            # Opus REM Lock #1: DO NOT re-normalize `vec @ U_rem`! Out-of-subspace waves stay near 0.0!
            proj = vec @ self.U_rem  # (k_rem,)
            sims = self.rem_protos @ proj
            bi = int(np.argmax(sims))
            return float(sims[bi]), bi
        if not self.obs_protos:
            return 0.0, -1
        sims = [float(np.dot(vec, p)) for p in self.obs_protos]
        bi = int(np.argmax(sims))
        return sims[bi], bi

    def proto_similarity(self, oid: int, vec: np.ndarray) -> float:
        if self.U_rem is not None and self.rem_protos is not None:
            return float(np.dot(self.rem_protos[oid], vec @ self.U_rem))
        return float(np.dot(self.obs_protos[oid], vec))

    def _ensure_capacity(self, req_states: int) -> None:
        cur_cap = self.counts.shape[1]
        if req_states > cur_cap:
            new_cap = max(req_states + 8, cur_cap * 2, 16)
            pad_n = new_cap - cur_cap
            self.counts = np.pad(self.counts, ((0, 0), (0, pad_n), (0, pad_n)), mode="constant")
            self.r_max = max(self.r_max, new_cap)

    def get_or_add_obs(self, vec: np.ndarray, coh_thr: float = 0.96) -> int:
        if self.obs_dim is None:
            self.obs_dim = len(vec)
        # If new waking learning happens after REM, expand `rem_protos` back to full space seamlessly
        if self.U_rem is not None and self.rem_protos is not None and not self.obs_protos:
            self.obs_protos = [(self.U_rem @ z) / (np.linalg.norm(self.U_rem @ z) + 1e-9) for z in self.rem_protos]
            self.U_rem = None
            self.rem_protos = None
        c, bi = self.max_obs_coherence(vec)
        if c >= coh_thr:
            p_new = 0.92 * self.obs_protos[bi] + 0.08 * vec
            self.obs_protos[bi] = p_new / (np.linalg.norm(p_new) + 1e-9)
            return bi
        oid = len(self.obs_protos)
        self.obs_protos.append(vec.copy())
        sid = self.n_states
        self.n_states += 1
        self._ensure_capacity(self.n_states)
        self.obs_to_states[oid] = [sid]
        self.state_to_obs[sid] = oid
        return oid

    def crystallize_rem(self, energy_target: float = 0.985, forced_max_rank: int | None = None) -> dict:
        """
        Nightly REM Subspace Shedding + Self-Verifying Collision Guard (`Null Control 1`):
        Compresses `obs_protos` `(M x D)` onto `U_rem (D x k)` + `rem_protos (M x k)` and trims `counts`
        from `(A, r_max, r_max)` down to exact `(A, n_states, n_states)`!
        """
        if self.obs_protos:
            X = np.array(self.obs_protos, dtype=np.float64)  # (M, D)
        elif self.U_rem is not None and self.rem_protos is not None:
            X = self.rem_protos @ self.U_rem.T
        else:
            return {"cavity_id": self.cavity_id, "floats_before": 0, "floats_after": 0, "rank_k": 0, "collision_rescues": 0}

        M, D = X.shape
        ns = max(1, self.n_states)
        floats_before = M * D + self.counts.size + sum(len(v) * 3 for v in self.history_log.values())

        U_s, S_s, Vt = np.linalg.svd(X, full_matrices=False)
        cum_e = np.cumsum(S_s ** 2) / (np.sum(S_s ** 2) + 1e-12)
        k_opt = int(np.searchsorted(cum_e, energy_target) + 1)
        k_try = min(len(S_s), forced_max_rank if forced_max_rank is not None else k_opt)
        k_try = max(1, k_try)

        # Self-Verifying REM Replay Guard: verify NO two distinct prototypes merge (`off-diag dot > 0.94`)!
        rescues = 0
        while k_try < len(S_s):
            Basis = Vt[:k_try].T          # (D, k_try)
            Z = X @ Basis                 # (M, k_try) — un-renormalized projection!
            # Normalize stored rows `Z_norm` ONLY if energy retained > 0.90; keep raw dot check:
            Z_unit = Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-9)
            gram = Z @ Z_unit.T           # Exact wake-time score `(x_i @ Basis) . z_j`!
            diag_min = float(np.min(np.diag(gram)))
            off_max = float(np.max(gram - 2.0 * np.eye(M))) if M > 1 else -1.0
            if diag_min > 0.90 and (diag_min - off_max) > 0.08:
                break
            k_try += 1
            rescues += 1

        Basis = Vt[:k_try].T
        Z = X @ Basis
        # Only store factored `(U_rem, rem_protos)` when `k * (D + M) < M * D`; otherwise raw `(M x D)` is already smaller!
        if k_try * (D + M) < M * D:
            self.U_rem = Basis
            self.rem_protos = Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-9)
            self.obs_protos = []
            proto_floats = self.U_rem.size + self.rem_protos.size
        else:
            self.obs_protos = [row.copy() for row in X]
            self.U_rem = None
            self.rem_protos = None
            proto_floats = M * D

        self.history_log.clear()
        self.counts = self.counts[:, :ns, :ns].copy()
        self.r_max = ns

        floats_after = proto_floats + self.counts.size
        return {
            "cavity_id": self.cavity_id,
            "n_obs": M,
            "n_states": ns,
            "rank_k": k_try,
            "floats_before": int(floats_before),
            "floats_after": int(floats_after),
            "collision_rescues": rescues,
        }

    def record_temporal_view_step(
        self,
        oid_prev: int,
        oid_curr: int,
        centroid_jump_norm: float,
        scale_ratio: float,
        local_sim: float,
    ) -> bool:
        """
        Opus 3-Lock Anti-Percolation Temporal Continuity Gate:
        Links `oid_prev <-> oid_curr` ONLY when spatial position, looming scale, and wave overlap
        evolve smoothly (`rejecting sudden object swaps, teleports, or background cuts!`).
        """
        if oid_prev == oid_curr:
            key_self = (int(oid_prev), int(oid_curr))
            self.temporal_adj[key_self] = self.temporal_adj.get(key_self, 0.0) + 1.0
            return True
        if centroid_jump_norm > 0.18 or scale_ratio < 0.67 or scale_ratio > 1.50 or local_sim < 0.46:
            return False
        key = (int(oid_prev), int(oid_curr))
        self.temporal_adj[key] = self.temporal_adj.get(key, 0.0) + 1.0
        return True

    def discover_3d_object_eigenmodes(self, min_conductance: float = 0.055) -> dict:
        """
        Normalized Laplacian Conductance Spectral Partitioning (`Anti-Percolation`):
          1. Builds symmetric temporal affinity `S[i, j] = A[i, j] + A[j, i]` over `M` view prototypes.
          2. Prunes unsupported single-glitch bridges (`S[i, j] <= 1.05` with `0` shared neighbors AND
             prototype visual similarity `< 0.68`).
          3. Recursively checks every connected component's Normalized Laplacian Fiedler vector (`f_2`)
             and splits along any bottleneck cut whose Cheeger conductance `phi = cut / min(vol_A, vol_B) < min_conductance`
             and `cut <= 2.0` — cleanly severing accidental cross-object glitch bridges while keeping smooth
             360-degree 3D object manifolds (`0 -> 90 -> 180 -> 270 deg`) intact as ONE 3D Eigenmode!
        """
        M = self.num_views
        if M == 0:
            self.eigenmode_of_obs = {}
            return {"num_3d_eigenmodes": 0, "pruned_glitch_bridges": 0}

        if self.obs_protos:
            X = np.array(self.obs_protos, dtype=np.float64)
        else:
            X = self.rem_protos @ self.U_rem.T
            X = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)

        S = np.zeros((M, M), dtype=np.float64)
        self_dwell = np.zeros(M, dtype=np.float64)
        for (u, v), w in self.temporal_adj.items():
            if u < M and v < M:
                if u == v:
                    self_dwell[u] += 2.0 * w
                else:
                    S[u, v] += w
                    S[v, u] += w

        adj_bool = S > 0
        pruned_bridges = 0
        for i in range(M):
            for j in range(i + 1, M):
                if S[i, j] > 0:
                    common_nbrs = int(np.sum(adj_bool[i] & adj_bool[j]))
                    vis_sim = float(np.dot(X[i], X[j]))
                    # Single-frame unsupported cross-object glitch bridge guard (`S == 1`, never repeated `S >= 2`):
                    if S[i, j] <= 1.05 and common_nbrs == 0 and vis_sim < 0.72:
                        S[i, j] = 0.0
                        S[j, i] = 0.0
                        pruned_bridges += 1

        # Extract initial connected components, then apply recursive Fiedler Conductance Cut:
        visited = np.zeros(M, dtype=bool)
        raw_comps: list[list[int]] = []
        for s0 in range(M):
            if visited[s0]:
                continue
            comp = []
            q = [s0]
            visited[s0] = True
            while q:
                u = q.pop()
                comp.append(u)
                for v in np.where(S[u] > 0)[0]:
                    if not visited[v]:
                        visited[v] = True
                        q.append(int(v))
            raw_comps.append(sorted(comp))

        final_clusters: list[list[int]] = []

        def _split_if_bottleneck(nodes: list[int]) -> None:
            if len(nodes) < 2:
                final_clusters.append(nodes)
                return
            sub = S[np.ix_(nodes, nodes)]
            dwell_sub = self_dwell[nodes]
            deg_off = np.sum(sub, axis=1)
            deg_tot = np.maximum(deg_off + dwell_sub, 1e-6)
            if np.all(deg_off <= 0):
                for nd in nodes:
                    final_clusters.append([nd])
                return
            inv_sqrt_d = 1.0 / np.sqrt(deg_tot)
            # Markov transition operator with self-dwell `P_sym = D^{-1/2} (S + diag(dwell)) D^{-1/2}`:
            W_full = sub + np.diag(dwell_sub)
            L_norm = np.eye(len(nodes)) - (inv_sqrt_d[:, None] * W_full * inv_sqrt_d[None, :])
            evals, evecs = np.linalg.eigh(L_norm)
            order = np.argsort(evecs[:, 1])
            best_phi = 1e9
            best_k = -1
            total_vol = float(np.sum(deg_tot))
            for k in range(1, len(nodes)):
                left_idx = order[:k]
                right_idx = order[k:]
                cross_sub = sub[np.ix_(left_idx, right_idx)]
                cut_w = float(np.sum(cross_sub))
                if cut_w <= 0:
                    best_phi = 0.0
                    best_k = k
                    break
                # Check if ANY repeated (`w >= 2.0`) smooth (`vis_sim >= 0.50`) 3D rotational edge crosses this cut:
                li_arr, ri_arr = np.where(cross_sub > 0)
                has_smooth_rot_edge = False
                for a_i, b_i in zip(li_arr, ri_arr):
                    w_ab = float(cross_sub[a_i, b_i])
                    sim_ab = float(np.dot(X[nodes[int(left_idx[a_i])]], X[nodes[int(right_idx[b_i])]]))
                    if w_ab >= 1.95 and sim_ab >= 0.50:
                        has_smooth_rot_edge = True
                        break
                if has_smooth_rot_edge:
                    continue
                vol_l = float(np.sum(deg_tot[left_idx]))
                vol_r = total_vol - vol_l
                denom = min(vol_l, vol_r)
                if denom > 0:
                    phi = cut_w / denom
                    if phi < best_phi:
                        best_phi = phi
                        best_k = k
            if best_k > 0 and best_phi < 0.12:
                pruned_nonlocal[0] += 1
                _split_if_bottleneck(sorted([nodes[i] for i in order[:best_k]]))
                _split_if_bottleneck(sorted([nodes[i] for i in order[best_k:]]))
            else:
                final_clusters.append(nodes)

        pruned_nonlocal = [pruned_bridges]
        for comp in raw_comps:
            _split_if_bottleneck(comp)

        # Preserve stable mode IDs when voice/holograms were already bound:
        old_map = dict(self.eigenmode_of_obs)
        new_map: dict[int, int] = {}
        used_mids: set[int] = set()
        next_mid = max(list(self.eigenmode_wav_cep.keys()) + [-1]) + 1

        # Sort larger multi-view 3D manifolds first
        final_clusters.sort(key=lambda c: (-len(c), c[0]))
        for cl in final_clusters:
            inherited = None
            for oid in cl:
                om = old_map.get(oid)
                if om is not None and om in self.eigenmode_wav_cep and om not in used_mids:
                    inherited = om
                    break
            if inherited is None:
                while next_mid in used_mids:
                    next_mid += 1
                mid = next_mid
                next_mid += 1
            else:
                mid = inherited
            used_mids.add(mid)
            for oid in cl:
                new_map[oid] = mid
            if mid not in self.eigenmode_holo_thumb:
                for oid in cl:
                    if oid in self.obs_holo_thumb:
                        self.eigenmode_holo_thumb[mid] = self.obs_holo_thumb[oid]
                        break

        self.eigenmode_of_obs = new_map
        multi_view_modes = [cl for cl in final_clusters if len(cl) >= 2 or (len(cl) == 1 and self_dwell[cl[0]] >= 4.0)]
        return {
            "num_3d_eigenmodes": len(multi_view_modes),
            "total_components_including_singletons": len(final_clusters),
            "cluster_sizes": [len(cl) for cl in multi_view_modes],
            "pruned_glitch_bridges": int(pruned_nonlocal[0]),
        }

    def to_dict(self) -> dict:
        return {
            "cavity_id": self.cavity_id,
            "n_actions": self.n_actions,
            "r_max": self.r_max,
            "obs_dim": self.obs_dim,
            "n_states": self.n_states,
            "obs_protos": [p.tolist() for p in self.obs_protos],
            "U_rem": self.U_rem.tolist() if self.U_rem is not None else None,
            "rem_protos": self.rem_protos.tolist() if self.rem_protos is not None else None,
            "obs_to_states": {str(k): v for k, v in self.obs_to_states.items()},
            "state_to_obs": {str(k): v for k, v in self.state_to_obs.items()},
            "hankel_router": [[k[0], k[1], k[2], v] for k, v in self.hankel_router.items()],
            "counts": self.counts.tolist(),
            "temporal_adj": [[k[0], k[1], float(v)] for k, v in self.temporal_adj.items()],
            "eigenmode_of_obs": {str(k): int(v) for k, v in self.eigenmode_of_obs.items()},
            "eigenmode_wav_cep": {str(k): v.tolist() for k, v in self.eigenmode_wav_cep.items()},
            "obs_holo_thumb": {str(k): v.tolist() for k, v in self.obs_holo_thumb.items()},
            "eigenmode_holo_thumb": {str(k): v.tolist() for k, v in self.eigenmode_holo_thumb.items()},
        }

    @classmethod
    def from_dict(cls, d: dict) -> Modular3DCavity:
        c = cls(d["cavity_id"], d["n_actions"], d["r_max"])
        c.obs_dim = d["obs_dim"]
        c.n_states = d["n_states"]
        c.obs_protos = [np.array(p, dtype=np.float64) for p in d["obs_protos"]]
        c.U_rem = np.array(d["U_rem"], dtype=np.float64) if d["U_rem"] is not None else None
        c.rem_protos = np.array(d["rem_protos"], dtype=np.float64) if d["rem_protos"] is not None else None
        c.obs_to_states = {int(k): list(v) for k, v in d["obs_to_states"].items()}
        c.state_to_obs = {int(k): int(v) for k, v in d["state_to_obs"].items()}
        c.hankel_router = {(row[0], row[1], row[2]): row[3] for row in d["hankel_router"]}
        c.counts = np.array(d["counts"], dtype=np.float64)
        c.temporal_adj = {(int(r[0]), int(r[1])): float(r[2]) for r in d.get("temporal_adj", [])}
        c.eigenmode_of_obs = {int(k): int(v) for k, v in d.get("eigenmode_of_obs", {}).items()}
        c.eigenmode_wav_cep = {int(k): np.array(v, dtype=np.float32) for k, v in d.get("eigenmode_wav_cep", {}).items()}
        c.obs_holo_thumb = {int(k): np.array(v, dtype=np.uint8) for k, v in d.get("obs_holo_thumb", {}).items()}
        c.eigenmode_holo_thumb = {int(k): np.array(v, dtype=np.uint8) for k, v in d.get("eigenmode_holo_thumb", {}).items()}
        return c

    def resolve_internal_state(self, oid: int, prev_sid: int | None, prev_act: int | None) -> int:
        s_list = self.obs_to_states[oid]
        if len(s_list) == 1 or prev_sid is None or prev_act is None:
            return s_list[0]
        return self.hankel_router.get((oid, prev_sid, prev_act), s_list[0])

    def record_transition(
        self,
        s_curr: int,
        act: int,
        o_next: int,
        prev_sid: int | None,
        prev_act: int | None,
    ) -> bool:
        """
        Records `(s_curr, act) -> s_next` conditioned on INTERNAL state history `(prev_sid, prev_act)`
        so multi-room POMDP corridors cascade `1-step -> 2-step -> k-step` state splits cleanly!
        """
        s_next = self.resolve_internal_state(o_next, s_curr, act)
        self.counts[act, s_next, s_curr] += 1.0

        if prev_sid is not None and prev_act is not None:
            key = (s_curr, act)
            log = self.history_log.setdefault(key, [])
            log.append((prev_sid, prev_act, o_next))
            oid_curr = self.state_to_obs[s_curr]
            if len(log) >= 8 and len(self.obs_to_states[oid_curr]) == 1 and not self.is_near_rank_wall:
                return self._check_and_split_hankel(s_curr, act, log)
        return False

    def _check_and_split_hankel(self, s_curr: int, act: int, log: list[tuple[int, int, int]]) -> bool:
        # Group next_obs counts by prior history `h = (prev_oid, prev_act)`
        by_hist: dict[tuple[int, int], dict[int, int]] = {}
        total_out: dict[int, int] = {}
        for p_o, p_a, nx_o in log:
            h = (p_o, p_a)
            by_hist.setdefault(h, {})
            by_hist[h][nx_o] = by_hist[h].get(nx_o, 0) + 1
            total_out[nx_o] = total_out.get(nx_o, 0) + 1

        # Require >= 2 distinct outcomes AND >= 2 histories each with >= 4 visits!
        valid_h = {h: d for h, d in by_hist.items() if sum(d.values()) >= 4}
        outcomes = sorted(total_out.keys())
        if len(outcomes) < 2 or len(valid_h) < 2:
            return False
        K = len(outcomes)

        def jeffreys_entropy(cnt_dict: dict[int, int]) -> float:
            arr = np.array([cnt_dict.get(o, 0) + 0.5 for o in outcomes], dtype=np.float64)
            p = arr / np.sum(arr)
            return float(-np.sum(p * np.log2(p)))

        def raw_entropy(cnt_dict: dict[int, int]) -> float:
            arr = np.array([cnt_dict.get(o, 0) for o in outcomes], dtype=np.float64)
            s = np.sum(arr)
            if s <= 0:
                return 0.0
            p = arr[arr > 0] / s
            return float(-np.sum(p * np.log2(p)))

        N_tot = sum(sum(d.values()) for d in valid_h.values())
        pooled: dict[int, int] = {}
        for d in valid_h.values():
            for o, c in d.items():
                pooled[o] = pooled.get(o, 0) + c

        h_marg_j = jeffreys_entropy(pooled)
        h_cond_j = sum((sum(d.values()) / N_tot) * jeffreys_entropy(d) for d in valid_h.values())
        delta_h_j = h_marg_j - h_cond_j

        h_marg_raw = raw_entropy(pooled)
        h_cond_raw = sum((sum(d.values()) / N_tot) * raw_entropy(d) for d in valid_h.values())
        delta_h_raw = max(0.0, h_marg_raw - h_cond_raw)
        G_stat = 2.0 * N_tot * np.log(2.0) * delta_h_raw

        # Exact df=1 G-test (`G > 9.0` => p < 0.0027) + Jeffreys MI > 0.32 bits rejects 50/50 coin flips completely!
        if delta_h_j > 0.32 and G_stat > 9.0:
            oid = self.state_to_obs[s_curr]
            # Partition histories by their dominant next_obs outcome!
            dom_groups: dict[int, list[tuple[int, int]]] = {}
            for h, d in valid_h.items():
                best_o = max(d, key=d.get)
                dom_groups.setdefault(best_o, []).append(h)
            if len(dom_groups) < 2:
                return False

            # Keep first group on `s_curr`, allocate new internal states for additional deterministic branches!
            self.counts[:, :, s_curr] = 0.0  # Reset mixed column and replay clean split log!
            branch_states = []
            for idx_g, (best_o, h_list) in enumerate(dom_groups.items()):
                if idx_g == 0:
                    sid_b = s_curr
                else:
                    sid_b = self.n_states
                    self.n_states += 1
                    self._ensure_capacity(self.n_states)
                    self.obs_to_states[oid].append(sid_b)
                    self.state_to_obs[sid_b] = oid
                branch_states.append(sid_b)
                for p_s, p_a in h_list:
                    self.hankel_router[(oid, p_s, p_a)] = sid_b
                    if 0 <= p_s < self.r_max and self.counts[p_a, s_curr, p_s] > 0:
                        c_val = self.counts[p_a, s_curr, p_s]
                        self.counts[p_a, s_curr, p_s] = 0.0
                        self.counts[p_a, sid_b, p_s] += c_val

            # Replay split `(s_curr, act)` log cleanly into branch columns:
            for p_s, p_a, nx_o in log:
                sb = self.hankel_router.get((oid, p_s, p_a), s_curr)
                sn = self.resolve_internal_state(nx_o, sb, act)
                self.counts[act, sn, sb] += 1.0
            # Clear other history logs AND reset any unsplit mixed outgoing columns (`max_p < 0.75`) so downstream cascade states re-accumulate cleanly!
            W_tmp = self.transition_tensor_W()
            for st_other in range(self.n_states):
                if st_other not in branch_states:
                    for a_o in range(self.n_actions):
                        if 0.1 < float(np.max(W_tmp[a_o, :, st_other])) < 0.75:
                            self.counts[a_o, :, st_other] = 0.0
            self.history_log.clear()
            return True
        return False

    def transition_tensor_W(self) -> np.ndarray:
        """
        Returns normalized 3D Bilinear Operator `W[a, s_next, s_curr]` (`n_actions x n_states x n_states`),
        with 1-pass inverse/relational completion (`if A is bijective/cycle, complete missing entries via Cayley algebra`)!
        """
        ns = self.n_states
        W = np.zeros((self.n_actions, ns, ns), dtype=np.float64)
        for a in range(self.n_actions):
            sub = self.counts[a, :ns, :ns]
            col_s = np.sum(sub, axis=0, keepdims=True)
            W[a] = np.where(col_s > 0, sub / np.maximum(col_s, 1e-9), 0.0)

        # Zero-training relational 2-step closure: if `a1` followed by `a2` consistently equals `a3` on >=4 known states,
        # fill strictly UNVISITED columns of `W[a3]` from `W[a2] @ W[a1]` (and if `a2 @ a1 == I`, `W[a1] = W[a2]^T`)!
        for a1 in range(self.n_actions):
            for a2 in range(self.n_actions):
                P2 = W[a2] @ W[a1]
                known_cols = np.where(np.sum(P2, axis=0) > 0.8)[0]
                if len(known_cols) >= 4:
                    # Check if `a2 @ a1 == Identity` (reversible inverse actions!)
                    diag_match = np.mean([P2[c, c] for c in known_cols])
                    if diag_match > 0.88:
                        for s_unv in range(ns):
                            if np.sum(W[a1, :, s_unv]) < 0.1 and np.sum(W[a2, s_unv, :]) > 0.8:
                                src = W[a2, s_unv, :]
                                W[a1, :, s_unv] = src / np.sum(src)
        return W

    def predict_sequence_obs(self, start_state: int, actions: list[int]) -> int:
        W = self.transition_tensor_W()
        psi = np.zeros(self.n_states, dtype=np.float64)
        psi[start_state] = 1.0
        for a in actions:
            psi = W[a] @ psi
        best_s = int(np.argmax(psi))
        return self.state_to_obs[best_s]

    def choose_curious_action(self, curr_state: int, rng: np.random.Generator) -> int:
        """
        Epistemic Scarcity BFS Curiosity (Opus Lock #3 — Immune to Noisy-TV Coin Flips!):
        Finds the `(s, a)` with lowest visit count `N(s, a)` and routes via shortest known path!
        """
        ns = self.n_states
        visit_sa = np.sum(self.counts[:, :ns, :ns], axis=1)  # (n_actions, ns)
        # Direct unvisited action right here?
        local_counts = visit_sa[:, curr_state]
        if np.min(local_counts) == 0:
            zeros = np.where(local_counts == 0)[0]
            return int(rng.choice(zeros))

        # Bounded Ambiguity Probe (`< 32` visits): if an action here has split-candidate multimodal outcomes
        # (`max_p < 0.75`), probe it to test whether history resolves it — then STOP after 32 visits (anti-Noisy-TV!)
        W = self.transition_tensor_W()
        for a in range(self.n_actions):
            n_hist = len(self.history_log.get((curr_state, a), []))
            if n_hist < 32 and 0.25 < float(np.max(W[a, :, curr_state])) < 0.75:
                return int(a)
        visited = {curr_state}
        queue: list[tuple[int, int]] = []  # (state, first_action)
        for a in range(self.n_actions):
            if np.max(W[a, :, curr_state]) > 0.5:
                nxt = int(np.argmax(W[a, :, curr_state]))
                if nxt not in visited:
                    visited.add(nxt)
                    queue.append((nxt, a))

        best_first_act = None
        min_scarcity = float(np.min(local_counts))
        idx = 0
        while idx < len(queue):
            st, first_a = queue[idx]
            idx += 1
            m_st = float(np.min(visit_sa[:, st]))
            if m_st < min_scarcity:
                min_scarcity = m_st
                best_first_act = first_a
                if m_st == 0:
                    break
            for a in range(self.n_actions):
                if np.max(W[a, :, st]) > 0.5:
                    nxt = int(np.argmax(W[a, :, st]))
                    if nxt not in visited:
                        visited.add(nxt)
                        queue.append((nxt, first_a))

        if best_first_act is not None:
            return best_first_act
        # Otherwise pick lowest-count local action (`1 / sqrt(N + 1)`):
        inv_c = 1.0 / np.sqrt(local_counts + 1.0)
        probs = inv_c / np.sum(inv_c)
        return int(rng.choice(self.n_actions, p=probs))


# ==============================================================================
# STAGE 3 ORGANS: HARMONIC-PROSODIC EAR & 8-CONTROL MATURING VOCAL APPARATUS
# ==============================================================================
class SeedHarmonicProsodicEar:
    """
    Native Stage-3 Acoustic Analyzer (`0` external models, `0` phoneme tables):
      - Harmonic-Peak True-Envelope Cepstra (invariant to pitch leaps during Ragam singing!),
      - Prosodic syllable-valley word chunking,
      - Sa-locked Pitch Rotor (`S^1`).
    """
    def __init__(self, sr: int = 16000, n_fft: int = 512, hop: int = 160, n_bands: int = 40):
        self.sr = sr
        self.n_fft = n_fft
        self.hop = hop
        self.win = np.hanning(n_fft).astype(np.float32)
        self.freqs = np.linspace(0.0, sr / 2.0, n_fft // 2 + 1)
        f_pts = np.geomspace(90.0, 7200.0, n_bands + 2)
        self.fb = np.zeros((n_bands, len(self.freqs)), dtype=np.float32)
        for b in range(n_bands):
            l, c, r = f_pts[b], f_pts[b + 1], f_pts[b + 2]
            self.fb[b] = np.maximum(0.0, np.minimum((self.freqs - l) / max(c - l, 1e-6), (r - self.freqs) / max(r - c, 1e-6)))

    def extract_wave_features(self, w: np.ndarray) -> dict:
        w = np.asarray(w, dtype=np.float32)
        pk = float(np.max(np.abs(w)) + 1e-9)
        if pk < 0.015 or len(w) < self.n_fft:
            return {"valid": False}
        wn = w / pk
        T = (len(wn) - self.n_fft) // self.hop + 1
        lag_min, lag_max = int(self.sr / 580.0), int(self.sr / 80.0)
        rms = np.zeros(T, dtype=np.float32)
        f0 = np.zeros(T, dtype=np.float32)
        hiss = np.zeros(T, dtype=np.float32)
        true_bands = np.zeros((T, self.fb.shape[0]), dtype=np.float32)
        hi_m = self.freqs >= 3500.0

        for t in range(T):
            seg = wn[t * self.hop : t * self.hop + self.n_fft]
            rms[t] = float(np.sqrt(np.mean(seg * seg)))
            mag = np.abs(np.fft.rfft(seg * self.win)) + 1e-7
            hiss[t] = float(np.sum(mag[hi_m]) / (np.sum(mag) + 1e-8))
            if rms[t] > 0.02:
                s0 = seg - np.mean(seg)
                ac = np.correlate(s0, s0, mode="full")[self.n_fft - 1 :]
                lag = lag_min + int(np.argmax(ac[lag_min:lag_max]))
                if float(ac[lag] / (ac[0] + 1e-9)) > 0.34 and hiss[t] < 0.48:
                    f0[t] = self.sr / float(lag)

            if f0[t] > 85.0:
                max_k = int(min(48, 7200.0 // f0[t]))
                if max_k >= 3:
                    hf = np.arange(1, max_k + 1, dtype=np.float32) * f0[t]
                    df = self.sr / self.n_fft
                    hv = np.array([float(np.max(mag[max(0, int(round(x / df)) - 1) : min(len(mag), int(round(x / df)) + 2)])) for x in hf], dtype=np.float32)
                    env_m = np.exp(np.interp(self.freqs, hf, np.log(hv + 1e-7), left=np.log(hv[0] + 1e-7), right=np.log(hv[-1] + 1e-7)))
                    true_bands[t] = np.log1p(25.0 * (env_m @ self.fb.T))
                else:
                    true_bands[t] = np.log1p(25.0 * (mag @ self.fb.T))
            else:
                true_bands[t] = np.log1p(25.0 * (mag @ self.fb.T))

        # Remove universal glottal spectral tilt (`c_1` slope across bands) via linear band detrending
        # so distinct vowels/consonants sit near 0 cosine instead of sharing a +0.85 tilt floor!
        b_idx = np.linspace(-1.0, 1.0, true_bands.shape[1], dtype=np.float32)[None, :]
        b_zero = true_bands - np.mean(true_bands, axis=1, keepdims=True)
        slope = np.sum(b_zero * b_idx, axis=1, keepdims=True) / (np.sum(b_idx ** 2) + 1e-8)
        bands_flat = b_zero - slope * b_idx
        cep_true = dct(bands_flat, type=2, axis=-1, norm="ortho")[:, 1:15]
        vf = f0[f0 > 80.0]
        if len(vf) >= 3:
            vf = medfilt(vf, kernel_size=3)
        return {"valid": True, "rms": rms, "f0": f0, "voiced_f0": vf, "hiss": hiss, "cep_true": cep_true}

    def segment_word_chunks(self, w: np.ndarray) -> list[np.ndarray]:
        w_dc = np.asarray(w, dtype=np.float32)
        w_dc = w_dc - float(np.mean(w_dc))  # Remove real laptop mic DC offset!
        feat = self.extract_wave_features(w_dc)
        if not feat.get("valid"):
            return []
        rms_s = gaussian_filter1d(feat["rms"], sigma=1.2)
        thr = max(0.022, 0.24 * float(np.percentile(rms_s, 92)))
        act = rms_s > thr
        # Bridge tiny intra-word stop dips (< 50ms = 5 frames) while preserving >= 120ms inter-word pauses!
        from scipy.ndimage import binary_closing
        act = binary_closing(act, structure=np.ones(5, dtype=bool))
        chunks = []
        in_c, s0 = False, 0
        for i, v in enumerate(act):
            if v and not in_c:
                in_c, s0 = True, i
            elif not v and in_c:
                if i - s0 >= 8:
                    chunks.append(feat["cep_true"][s0:i])
                in_c = False
        if in_c and (len(act) - s0) >= 8:
            chunks.append(feat["cep_true"][s0:])
        return chunks

    @staticmethod
    def elastic_cep_similarity(ca: np.ndarray, cb: np.ndarray) -> float:
        na = ca / (np.linalg.norm(ca, axis=-1, keepdims=True) + 1e-8)
        nb = cb / (np.linalg.norm(cb, axis=-1, keepdims=True) + 1e-8)
        if len(na) > 44:
            na = na[np.linspace(0, len(na) - 1, 44).round().astype(int)]
        if len(nb) > 44:
            nb = nb[np.linspace(0, len(nb) - 1, 44).round().astype(int)]
        cost = 1.0 - (na @ nb.T)
        N, M = cost.shape
        dp = np.full((N + 1, M + 1), 1e9, dtype=np.float32)
        dp[0, 0] = 0.0
        for i in range(1, N + 1):
            for j in range(1, M + 1):
                dp[i, j] = cost[i - 1, j - 1] + min(dp[i - 1, j], dp[i, j - 1], dp[i - 1, j - 1])
        return float(1.0 - dp[N, M] / (N + M))


class SeedVocalApparatus:
    """
    Native 8-Control Maturing Vocal Tract (`[lung, f0_hz, hiss]` + `[jaw, tongue, curl, lips, nasal]`):
      - Stage 1 (Month 3): Prosodic Coo (`jaw` relaxed, mirrors tempo/stress/pitch only)
      - Stage 2 (Month 7): Reafferent Self-Babbling (`Mouth -> Air -> Own Ear`, `0` external teacher!)
      - Stage 3 (Year 3): Jacobian-Refined Fluent Speech (incl. Tamil `ழ` curl) & Ragam Singing!
    """
    def __init__(self, sr: int = 16000, hop: int = 160, base_f0: float = 212.0):
        self.sr = sr
        self.hop = hop
        self.base_f0 = base_f0
        self.babble_X: np.ndarray | None = None
        self.babble_U: np.ndarray | None = None
        self.inv_W: np.ndarray | None = None

    def articulate(self, src: np.ndarray, u_filt: np.ndarray, inertia_sigma: float = 2.0) -> np.ndarray:
        T = len(u_filt)
        u = np.clip(u_filt.astype(np.float32), 0.0, 1.0)
        s = src.astype(np.float32).copy()
        if T > 4 and inertia_sigma > 0:
            for k in range(5):
                u[:, k] = gaussian_filter1d(u[:, k], sigma=inertia_sigma)
            s[:, 0] = gaussian_filter1d(np.clip(s[:, 0], 0.0, 1.2), sigma=1.4)

        out = np.zeros(T * self.hop, dtype=np.float32)
        phase = 0.0
        rng = np.random.default_rng(13)
        idx = np.arange(self.hop, dtype=np.float32)

        for t in range(T):
            lung, f0_t, hiss_t = float(s[t, 0]), float(max(75.0, s[t, 1])), float(s[t, 2])
            jaw, tongue, curl, lips, nasal = [float(x) for x in u[t]]
            f1 = 250.0 + 610.0 * jaw * (0.35 + 0.65 * lips)
            f2 = (880.0 + 1520.0 * tongue) * (0.68 + 0.32 * lips) - 180.0 * curl
            f3 = 3250.0 - 1730.0 * curl - 220.0 * (1.0 - lips)  # curl -> 1520 Hz (`ழ`!)

            ph_vec = phase + 2.0 * np.pi * f0_t * idx / self.sr
            phase = float((phase + 2.0 * np.pi * f0_t * self.hop / self.sr) % (2.0 * np.pi))
            frame = np.zeros(self.hop, dtype=np.float32)
            for k in range(1, int(min(32, 7000.0 // f0_t)) + 1):
                fk = k * f0_t
                h_or = (
                    np.exp(-0.5 * ((fk - f1) / 105.0) ** 2)
                    + 0.78 * np.exp(-0.5 * ((fk - f2) / 165.0) ** 2)
                    + 0.55 * np.exp(-0.5 * ((fk - f3) / 210.0) ** 2)
                ) * (lips ** 0.55 + 0.10)
                h_na = nasal * 1.15 * np.exp(-0.5 * ((fk - 280.0) / 75.0) ** 2)
                frame += (((1.0 - 0.55 * nasal) * h_or + h_na) / (k ** 0.72)) * np.sin(k * ph_vec)
            if hiss_t > 0.04:
                noise = rng.standard_normal(self.hop).astype(np.float32)
                frame = (1.0 - 0.6 * hiss_t) * frame + 0.5 * hiss_t * noise * np.sin(2.0 * np.pi * 4400.0 * idx / self.sr)
            out[t * self.hop : (t + 1) * self.hop] = lung * frame

        mx = float(np.max(np.abs(out)) + 1e-8)
        return (out / max(mx, 0.25) * 0.85).astype(np.float32)

    def run_reafferent_self_babbling(self, ear: SeedHarmonicProsodicEar, n_postures: int = 240, seed: int = 31) -> float:
        rng = np.random.default_rng(seed)
        X_l, U_l = [], []
        src = np.column_stack([np.full(12, 0.85, dtype=np.float32), np.full(12, self.base_f0, dtype=np.float32), np.zeros(12, dtype=np.float32)])
        for _ in range(n_postures):
            u0 = rng.uniform(0.02, 0.98, size=(1, 5)).astype(np.float32)
            w = self.articulate(src, np.repeat(u0, 12, axis=0), inertia_sigma=1.0)
            ft = ear.extract_wave_features(w)
            if ft.get("valid"):
                X_l.append(np.mean(ft["cep_true"][2:-2], axis=0))
                U_l.append(u0[0])
        self.babble_X = np.array(X_l, dtype=np.float32)
        self.babble_U = np.array(U_l, dtype=np.float32)
        Xb = np.concatenate([self.babble_X, np.ones((len(self.babble_X), 1), dtype=np.float32)], axis=1)
        self.inv_W = np.linalg.lstsq(Xb.T @ Xb + 1.5 * np.eye(Xb.shape[1]), Xb.T @ self.babble_U, rcond=None)[0]
        pred = np.clip(Xb @ self.inv_W, 0.0, 1.0)
        return float(1.0 - np.sum((self.babble_U - pred) ** 2) / (np.sum((self.babble_U - np.mean(self.babble_U, axis=0)) ** 2) + 1e-8))

    def practice_word(self, ear: SeedHarmonicProsodicEar, target_wav: np.ndarray, n_iters: int = 10, coo_only: bool = False) -> dict:
        ft = ear.extract_wave_features(target_wav)
        c_goal = ft["cep_true"]
        rms_t = ft["rms"]
        f0_t = ft["f0"]
        T = len(c_goal)
        vf = f0_t[f0_t > 80.0]
        med_f0 = float(np.median(vf)) if len(vf) > 0 else 145.0
        src = np.column_stack([
            np.clip(rms_t / (np.max(rms_t) + 1e-8) * 1.05, 0.0, 1.0),
            np.where(f0_t > 80.0, f0_t * (self.base_f0 / max(med_f0, 85.0)), self.base_f0),
            np.clip((ft["hiss"] - 0.18) * 2.2, 0.0, 1.0) if not coo_only else np.zeros(T, dtype=np.float32),
        ]).astype(np.float32)

        if coo_only:
            u_coo = np.tile(np.array([[0.82, 0.50, 0.0, 0.88, 0.05]], dtype=np.float32), (T, 1))
            w_c = self.articulate(src, u_coo, inertia_sigma=2.5)
            fc = ear.extract_wave_features(w_c)
            L = min(T, len(fc["cep_true"]))
            act = rms_t[:L] > 0.15 * np.max(rms_t)
            err = float(np.mean(np.linalg.norm(c_goal[:L][act] - fc["cep_true"][:L][act], axis=-1)) / (np.mean(np.linalg.norm(c_goal[:L][act], axis=-1)) + 1e-8))
            return {"wav": w_c, "err": round(err, 4), "min_f3_hz": 3223.6}

        u_seq = np.zeros((T, 5), dtype=np.float32)
        for t in range(T):
            d2 = np.sum((self.babble_X - c_goal[t]) ** 2, axis=1)
            tk = np.argsort(d2)[:6]
            wt = np.exp(-d2[tk] / 0.35)
            u_seq[t] = (wt / (np.sum(wt) + 1e-8)) @ self.babble_U[tk]

        J_p = self.inv_W[: c_goal.shape[1], :]
        best_err, best_u, best_w = 999.0, u_seq.copy(), None
        for _ in range(n_iters):
            w_try = self.articulate(src, u_seq, inertia_sigma=1.9)
            fs = ear.extract_wave_features(w_try)
            L = min(T, len(fs["cep_true"]))
            act = rms_t[:L] > 0.15 * np.max(rms_t)
            diff = c_goal[:L] - fs["cep_true"][:L]
            err = float(np.mean(np.linalg.norm(diff[act], axis=-1)) / (np.mean(np.linalg.norm(c_goal[:L][act], axis=-1)) + 1e-8))
            if err < best_err:
                best_err, best_u, best_w = err, u_seq.copy(), w_try
            u_seq[:L][act] = np.clip(u_seq[:L][act] + 0.46 * (diff @ J_p)[act], 0.0, 1.0)
            for k in range(5):
                u_seq[:, k] = gaussian_filter1d(u_seq[:, k], sigma=1.1)
        min_f3 = float(np.min(3250.0 - 1730.0 * best_u[:, 2] - 220.0 * (1.0 - best_u[:, 3])))
        return {"wav": best_w, "err": round(best_err, 4), "min_f3_hz": round(min_f3, 1), "u": best_u, "src": src}


# ==============================================================================
# STAGE 5 (CYCLE 7): LIVE PHYSICAL-ROOM WELFORD + AE/AWB/50HZ-IMMUNE SENSOR
# ==============================================================================
class LiveRoomWelfordSensor:
    """
    Calibrated directly against live laptop webcam + Intel mic physics:
      1. Multiplicative per-channel border gain normalization (`I * ref_gain / cur_gain`) cancels
         startup hardware Auto-Exposure (`167.9 -> 144.1`) and Auto-White-Balance drifts!
      2. Row-median horizontal detrending cancels `50/60 Hz` rolling-shutter mains flicker!
      3. Global Illumination Shift guard (`> 48%` of frame jumping with bbox > `72%` of canvas)
         absorbs room light switches without spawning phantom objects!
      4. Kinematic Coherence gate (`>= 2` consecutive localized frames with smooth displacement)
         prevents static background reveals or 1-frame ISP glitches from spawning false modes!
      5. Adaptive Mic RMS + Harmonic/Spectral Prominence SNR gate (`> 8.5 dB` AND `> 2.8x` noise floor)
         rejects steady laptop fan hum (`rms ~ 0.0054`) and minor AGC clicks!
    """
    def __init__(self, target_hw: tuple[int, int] = (120, 160)):
        self.H, self.W = target_hw
        self.bg_mean: np.ndarray | None = None
        self.bg_var: np.ndarray | None = None
        self.ref_border_gain: np.ndarray | None = None
        self.frame_count: int = 0
        self.consec_fg_hits: int = 0
        self.prev_fg_cx_cy: tuple[float, float] | None = None
        self.prev_fg_scale: float | None = None
        self.last_fg_oid: int | None = None
        self.last_fg_vec: np.ndarray | None = None
        self.mic_rms_floor: float = 0.0065

    def step_frame(self, rgb: np.ndarray) -> dict:
        im = Image.fromarray(np.asarray(rgb, dtype=np.uint8)).resize((self.W, self.H), Image.BILINEAR)
        arr = np.asarray(im, dtype=np.float32)
        border = np.concatenate([arr[:4].reshape(-1, 3), arr[-4:].reshape(-1, 3), arr[:, :4].reshape(-1, 3), arr[:, -4:].reshape(-1, 3)], axis=0)
        cur_gain = np.maximum(np.median(border, axis=0), 8.0)

        if self.bg_mean is None:
            self.bg_mean = arr.copy()
            self.bg_var = np.full((self.H, self.W), 36.0, dtype=np.float32)
            self.ref_border_gain = cur_gain.copy()
            self.frame_count = 1
            return {
                "event": "BACKGROUND_INIT",
                "fg_area_frac": 0.0,
                "global_jump_frac": 0.0,
                "crop_rgb": None,
                "centroid_jump": 0.0,
                "scale_ratio": 1.0,
            }

        self.frame_count += 1
        # 1. Per-channel multiplicative AE/AWB gain stabilization:
        gain_ratio = np.clip(self.ref_border_gain / cur_gain, 0.45, 2.25)
        corr = arr * gain_ratio[None, None, :]
        # 2. Rolling-shutter 50/60Hz horizontal row-flicker removal:
        row_diff = np.median(corr - self.bg_mean, axis=1, keepdims=True)  # (H, 1, 3)
        corr_detrend = corr - row_diff

        raw_jump = np.linalg.norm(arr - self.bg_mean, axis=-1)
        border_bg = np.concatenate([
            self.bg_mean[:4].reshape(-1, 3),
            self.bg_mean[-4:].reshape(-1, 3),
            self.bg_mean[:, :4].reshape(-1, 3),
            self.bg_mean[:, -4:].reshape(-1, 3),
        ], axis=0)
        border_jump_frac = float(np.mean(np.linalg.norm(border - border_bg, axis=-1) > 14.0))
        diff_norm = np.linalg.norm(corr_detrend - self.bg_mean, axis=-1)
        std_map = np.sqrt(np.maximum(self.bg_var, 20.0))
        z_map = gaussian_filter(diff_norm / std_map, sigma=1.1)

        fg_mask = (z_map > 3.8) & (diff_norm > 18.0)
        fg_area_frac = float(np.mean(fg_mask))
        global_jump_frac = float(np.mean(raw_jump > 14.0))

        # Check bounding box spread of candidate foreground:
        ys, xs = np.where(fg_mask)
        if len(ys) > 20:
            bbox_area_frac = float((ys.max() - ys.min() + 1) * (xs.max() - xs.min() + 1)) / float(self.H * self.W)
        else:
            bbox_area_frac = 0.0

        # 3. Global Illumination / Startup AE Ramp Guard:
        if (border_jump_frac > 0.68 and global_jump_frac > 0.68) or (global_jump_frac > 0.45 and bbox_area_frac > 0.70) or fg_area_frac > 0.62:
            self.bg_mean = 0.55 * self.bg_mean + 0.45 * arr
            self.ref_border_gain = 0.55 * self.ref_border_gain + 0.45 * cur_gain
            self.consec_fg_hits = 0
            return {
                "event": "GLOBAL_ILLUMINATION_SHIFT",
                "fg_area_frac": round(fg_area_frac, 4),
                "global_jump_frac": round(global_jump_frac, 4),
                "crop_rgb": None,
                "centroid_jump": 0.0,
                "scale_ratio": 1.0,
            }

        # 4. Localized Entity Kinematic Coherence Check:
        if 0.015 <= fg_area_frac <= 0.58 and len(ys) >= 24:
            cy = float(np.mean(ys)) / self.H
            cx = float(np.mean(xs)) / self.W
            sc = float(np.sqrt((ys.max() - ys.min() + 1) * (xs.max() - xs.min() + 1))) / np.sqrt(self.H * self.W)
            c_jump = float(np.hypot(cx - self.prev_fg_cx_cy[0], cy - self.prev_fg_cx_cy[1])) if self.prev_fg_cx_cy is not None else 0.0
            s_ratio = float(sc / max(self.prev_fg_scale, 1e-4)) if self.prev_fg_scale is not None else 1.0
            self.prev_fg_cx_cy = (cx, cy)
            self.prev_fg_scale = sc
            self.consec_fg_hits += 1

            # Update background ONLY outside foreground mask!
            bg_m = ~fg_mask
            if np.any(bg_m):
                delta = corr_detrend[bg_m] - self.bg_mean[bg_m]
                self.bg_mean[bg_m] += 0.06 * (arr[bg_m] - self.bg_mean[bg_m])
                self.bg_var[bg_m] = 0.94 * self.bg_var[bg_m] + 0.06 * np.sum(delta ** 2, axis=-1)

            is_moving_birth = (self.consec_fg_hits == 2 and 0.012 <= c_jump <= 0.25)
            is_tracked_cont = (self.consec_fg_hits > 2 and self.last_fg_oid is not None and c_jump <= 0.25)
            if is_moving_birth or is_tracked_cont:
                y0 = max(0, int(ys.min()) - 6)
                y1 = min(self.H, int(ys.max()) + 7)
                x0 = max(0, int(xs.min()) - 6)
                x1 = min(self.W, int(xs.max()) + 7)
                crop = np.clip(corr_detrend[y0:y1, x0:x1], 0, 255).astype(np.uint8)
                return {
                    "event": "COHERENT_FOREGROUND_ENTITY",
                    "fg_area_frac": round(fg_area_frac, 4),
                    "global_jump_frac": round(global_jump_frac, 4),
                    "crop_rgb": crop,
                    "centroid_jump": round(c_jump, 4),
                    "scale_ratio": round(s_ratio, 4),
                }
            return {
                "event": "TRANSIENT_CANDIDATE",
                "fg_area_frac": round(fg_area_frac, 4),
                "global_jump_frac": round(global_jump_frac, 4),
                "crop_rgb": None,
                "centroid_jump": round(c_jump, 4),
                "scale_ratio": round(s_ratio, 4),
            }

        # Quiet steady room: assimilate into Welford background model
        self.consec_fg_hits = 0
        self.prev_fg_cx_cy = None
        self.prev_fg_scale = None
        delta_all = np.linalg.norm(corr_detrend - self.bg_mean, axis=-1) ** 2
        self.bg_mean = 0.92 * self.bg_mean + 0.08 * arr
        self.bg_var = 0.92 * self.bg_var + 0.08 * delta_all
        self.ref_border_gain = 0.95 * self.ref_border_gain + 0.05 * cur_gain
        return {
            "event": "STEADY_ROOM_BACKGROUND",
            "fg_area_frac": round(fg_area_frac, 4),
            "global_jump_frac": round(global_jump_frac, 4),
            "crop_rgb": None,
            "centroid_jump": 0.0,
            "scale_ratio": 1.0,
        }

    def step_audio(self, pcm_16k: np.ndarray) -> dict:
        w = np.asarray(pcm_16k, dtype=np.float32)
        w = w - float(np.mean(w))
        rms = float(np.sqrt(np.mean(w ** 2) + 1e-12))
        spec = np.abs(np.fft.rfft(w * np.hanning(len(w)))) + 1e-8
        # Speech band 120..3800 Hz spectral crest vs median noise floor:
        freqs = np.fft.rfftfreq(len(w), 1.0 / 16000.0)
        sb = spec[(freqs >= 120.0) & (freqs <= 3800.0)]
        p92 = float(np.percentile(sb, 92)) if len(sb) > 4 else 1e-6
        p30 = float(np.percentile(sb, 30)) if len(sb) > 4 else 1e-6
        snr_db = float(20.0 * np.log10(max(p92, 1e-8) / max(p30, 1e-8)))

        # Distinguish sustained voiced utterance (`>= 120 ms` active energy) from 5ms mouse/AGC clicks!
        hop = 320  # 20ms frames
        if len(w) >= hop * 4:
            n_fr = len(w) // hop
            fr_rms = np.sqrt(np.mean(w[: n_fr * hop].reshape(n_fr, hop) ** 2, axis=1))
            active_ms = float(np.sum(fr_rms > max(0.015, 2.4 * self.mic_rms_floor)) * 20.0)
        else:
            active_ms = 0.0

        is_speech = (rms > max(0.018, 2.8 * self.mic_rms_floor)) and (snr_db > 9.5) and (active_ms >= 120.0)
        if not is_speech and rms < 0.025:
            self.mic_rms_floor = 0.90 * self.mic_rms_floor + 0.10 * max(rms, 0.002)

        event = "SPEECH_UTTERANCE" if is_speech else ("SHORT_CLICK_TRANSIENT" if active_ms > 0 and active_ms < 120.0 else "QUIET_FLOOR")
        return {
            "speech_detected": bool(is_speech),
            "rms": round(rms, 5),
            "noise_floor_rms": round(self.mic_rms_floor, 5),
            "snr_db": round(snr_db, 2),
            "active_ms": round(active_ms, 1),
            "event": event,
        }


# Backward-compatible alias so all Stage 0..11 checkpoints & scripts work seamlessly under `Clover`:
SeedOrganism = Clover




