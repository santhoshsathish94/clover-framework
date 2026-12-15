"""
clover/pure_unobstructed_gate_organism.py
=========================================
100% Unobstructed Learning — Zero Tokens, Zero Macros, Zero Pruners, Zero Channel Labels.

1. `PureAndOrXorGateCore`:
   Parallel cortical gate layers where every node connects two wires `(a, b)` and snaps at
   `eval()` (`hard=True`) to a single deterministic 2-input Boolean gate, each decomposing
   strictly into `0, 1, or 2` irreducible `{AND, OR, XOR}` (+ constant `0, 1`) primitives.
   Outputs are pure discrete majority thresholds over `K` binary `{0, 1}` gate wires (`zero`
   floating-point weights at inference!).

2. `SelfGroundedWaveSenses`:
   - `retina`: Sees raw continuous `RGB [3, 32, 32]` optical fields -> binary `{0, 1}` spikes
     grounded strictly by unlabeled self-supervised wave reconstruction (`0` bit labels!).
   - `cochlea`: Hears raw continuous `16 kHz [1, 1600]` random-phase waveforms -> binary `{0, 1}`
     spikes grounded strictly by unlabeled self-supervised spectral reconstruction (`0` bit labels!).
   - `wire_switchboard`: Connects grounded sensory spikes directly into Clover's learned
     `{AND, OR, XOR}` gate pins via pure discrete wire selection + optional `XOR(w, 1)` polarity!

3. `CloverUnifiedLightSoundGateOrganism`:
   Binds `SelfGroundedWaveSenses` + `PureAndOrXorGateCore` into one compact `allow_pickle=False`
   `.npz` organism executing `Light + Sound -> Pure {AND, OR, XOR} Gates` in microseconds.
"""

from __future__ import annotations

import math
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# Exact decomposition of all 16 2-wire Boolean ops into irreducible `{AND, OR, XOR}` (+ const 0/1) counts:
#   idx: (AND_count, OR_count, XOR_count, name)
#   Note: NOT(x) == XOR(x, 1) -> 1 XOR gate!
TWO_WIRE_GATE_COST: Tuple[Tuple[int, int, int, str], ...] = (
    (0, 0, 0, "0"),               # 0: 0
    (1, 0, 0, "AND(a,b)"),        # 1: a & b
    (1, 0, 1, "AND(a,XOR(b,1))"), # 2: a & ~b
    (0, 0, 0, "PASS_A"),          # 3: a
    (1, 0, 1, "AND(XOR(a,1),b)"), # 4: ~a & b
    (0, 0, 0, "PASS_B"),          # 5: b
    (0, 0, 1, "XOR(a,b)"),        # 6: a ^ b
    (0, 1, 0, "OR(a,b)"),         # 7: a | b
    (0, 1, 1, "XOR(OR(a,b),1)"),  # 8: ~(a | b)
    (0, 0, 2, "XOR(XOR(a,b),1)"), # 9: ~(a ^ b)
    (0, 0, 1, "XOR(b,1)"),        # 10: ~b
    (0, 1, 1, "OR(a,XOR(b,1))"),  # 11: a | ~b
    (0, 0, 1, "XOR(a,1)"),        # 12: ~a
    (0, 1, 1, "OR(XOR(a,1),b)"),  # 13: ~a | b
    (1, 0, 1, "XOR(AND(a,b),1)"), # 14: ~(a & b)
    (0, 0, 0, "1"),               # 15: 1
)


def eval_16_pure_two_wire_ops(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    ab = a * b
    na = 1.0 - a       # XOR(a, 1) on {0, 1}
    nb = 1.0 - b       # XOR(b, 1) on {0, 1}
    a_or_b = a + b - ab
    a_xor_b = a + b - 2.0 * ab
    z = torch.zeros_like(a)
    o = torch.ones_like(a)
    return torch.stack(
        [
            z, ab, a * nb, a, na * b, b, a_xor_b, a_or_b,
            1.0 - a_or_b, 1.0 - a_xor_b, nb, 1.0 - na * b, na, 1.0 - a * nb, 1.0 - ab, o,
        ],
        dim=-1,
    )


class PureAndOrXorGateCore(nn.Module):
    """
    Unobstructed parallel `{AND, OR, XOR}` gate fabric (`0` tokens, `0` macros, `0` pruners).
    In `hard=True` / `eval()`, 100% of internal wires and outputs are exact binary `{0, 1}`!
    """

    def __init__(
        self,
        n_in: int,
        n_out: int,
        depth: int = 6,
        width: int = 2850,
        seed: int = 42,
    ):
        super().__init__()
        assert width % n_out == 0, f"width ({width}) must be divisible by n_out ({n_out})"
        self.n_in = n_in
        self.n_out = n_out
        self.depth = depth
        self.width = width
        self.k_per_out = width // n_out

        g = torch.Generator().manual_seed(seed)
        cur = n_in
        self.gate_logits = nn.ParameterList()
        for l in range(depth):
            ia = torch.randint(0, cur, (width,), generator=g)
            ib = torch.randint(0, cur, (width,), generator=g)
            self.register_buffer(f"ia_{l}", ia)
            self.register_buffer(f"ib_{l}", ib)
            init_l = torch.randn(width, 16, generator=g) * 0.10
            init_l[:, 3] += 1.0  # Pass-through wire bias lets gradients traverse all layers naturally
            self.gate_logits.append(nn.Parameter(init_l))
            cur = width

    def forward_wires(self, x: torch.Tensor, hard: bool = False) -> torch.Tensor:
        W = x
        use_hard = hard or (not self.training)
        for l in range(self.depth):
            a = W[:, getattr(self, f"ia_{l}")]
            b = W[:, getattr(self, f"ib_{l}")]
            ops16 = eval_16_pure_two_wire_ops(a, b)
            if use_hard:
                gp = F.one_hot(self.gate_logits[l].argmax(dim=-1), num_classes=16).to(x.dtype)
            else:
                gp = torch.softmax(self.gate_logits[l], dim=-1)
            W = (ops16 * gp.unsqueeze(0)).sum(dim=-1)
        return W

    def forward_logits(self, x: torch.Tensor, hard: bool = False, tau_sum: float = 4.0) -> torch.Tensor:
        W = self.forward_wires(x, hard=hard)
        grp = W.view(x.shape[0], self.n_out, self.k_per_out)
        return (grp.sum(dim=-1) - 0.5 * self.k_per_out) / math.sqrt(self.k_per_out) * tau_sum

    @torch.no_grad()
    def predict_discrete_bits(self, x_bits: torch.Tensor) -> torch.Tensor:
        W = self.forward_wires(x_bits, hard=True)  # exact {0.0, 1.0}
        grp = W.view(x_bits.shape[0], self.n_out, self.k_per_out)
        return (grp.sum(dim=-1) > (0.5 * self.k_per_out)).float()

    @torch.no_grad()
    def count_active_primitive_gates(self) -> Dict[str, int]:
        """
        Traces backward from the top discrete wires (`dropping const/dead branches!`) and counts
        exact irreducible `{AND, OR, XOR}` primitives used by Clover's snapped discrete network.
        """
        op_choices = [p.argmax(dim=-1).cpu().tolist() for p in self.gate_logits]
        ia_list = [getattr(self, f"ia_{l}").cpu().tolist() for l in range(self.depth)]
        ib_list = [getattr(self, f"ib_{l}").cpu().tolist() for l in range(self.depth)]

        # Only top wires that are NOT constant 0 (op 0) or constant 1 (op 15) propagate dynamic signal!
        live = set(j for j in range(self.width) if op_choices[self.depth - 1][j] not in (0, 15))
        n_and = 0
        n_or = 0
        n_xor = 0
        n_nodes = 0

        for l in range(self.depth - 1, -1, -1):
            prev_live = set()
            for j in live:
                op = op_choices[l][j]
                ca, co, cx, _ = TWO_WIRE_GATE_COST[op]
                n_and += ca
                n_or += co
                n_xor += cx
                if (ca + co + cx) > 0:
                    n_nodes += 1
                # Propagate reachability strictly to wires that `op` actually depends on!
                if op in (1, 2, 4, 6, 7, 8, 9, 11, 13, 14):
                    prev_live.add(ia_list[l][j])
                    prev_live.add(ib_list[l][j])
                elif op in (3, 12):
                    prev_live.add(ia_list[l][j])
                elif op in (5, 10):
                    prev_live.add(ib_list[l][j])
            live = prev_live

        return {
            "AND": n_and,
            "OR": n_or,
            "XOR": n_xor,
            "total_and_or_xor_primitives": n_and + n_or + n_xor,
            "active_two_wire_nodes": n_nodes,
            "connected_input_pins": len(live),
        }


class SelfGroundedWaveSenses(nn.Module):
    """
    Eyes learn Light from Light; Ears learn Sound from Sound (`0` bit labels!).
    Then `wire_router` + `wire_flip` (`XOR` polarity) snap sensory spikes directly onto Gate Core pins.
    """

    def __init__(self, n_light_spikes: int = 8, n_sound_spikes: int = 8, n_gate_pins: int = 8):
        super().__init__()
        self.n_light_spikes = n_light_spikes
        self.n_sound_spikes = n_sound_spikes
        self.n_gate_pins = n_gate_pins

        self.retina = nn.Sequential(
            nn.Conv2d(3, 24, kernel_size=5, stride=2, padding=2),
            nn.GELU(),
            nn.Conv2d(24, 48, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten(),
            nn.Linear(48 * 16, n_light_spikes),
        )
        self.light_decoder = nn.Sequential(
            nn.Linear(n_light_spikes, 64),
            nn.GELU(),
            nn.Linear(64, 3 * 8 * 8),
        )

        self.cochlea_fb = nn.Conv1d(1, 48, kernel_size=129, stride=8, padding=64, bias=False)
        self.cochlea_conv = nn.Sequential(
            nn.Conv1d(48, 64, kernel_size=5, stride=2, padding=2),
            nn.GELU(),
        )
        self.cochlea_fc = nn.Linear(128, n_sound_spikes)
        self.sound_decoder = nn.Sequential(
            nn.Linear(n_sound_spikes, 64),
            nn.GELU(),
            nn.Linear(64, 33),
        )

        self.wire_router = nn.Parameter(torch.randn(n_gate_pins, n_light_spikes + n_sound_spikes) * 0.5)
        self.wire_flip = nn.Parameter(torch.zeros(n_gate_pins))

    def encode_spikes(self, rgb: torch.Tensor, wav: torch.Tensor, hard: bool = False) -> Tuple[torch.Tensor, torch.Tensor]:
        l_log = self.retina(rgb)
        fb = torch.log1p(self.cochlea_fb(wav).abs())
        c = self.cochlea_conv(fb)
        s_log = self.cochlea_fc(torch.cat([c.mean(dim=-1), c.amax(dim=-1)], dim=-1))
        if hard or (not self.training):
            return (l_log > 0.0).float(), (s_log > 0.0).float()
        sl = torch.sigmoid(l_log * 2.0)
        ss = torch.sigmoid(s_log * 2.0)
        return (l_log > 0.0).float() - sl.detach() + sl, (s_log > 0.0).float() - ss.detach() + ss

    def route_to_gate_pins(self, spikes_all: torch.Tensor, hard: bool = False) -> torch.Tensor:
        if hard or (not self.training):
            w = spikes_all[:, self.wire_router.argmax(dim=-1)]
            fl = (self.wire_flip > 0.0).float().unsqueeze(0)
            return w + fl - 2.0 * w * fl  # Pure discrete XOR(wire, polarity_bit)!
        pr = torch.softmax(self.wire_router, dim=-1)
        w = spikes_all @ pr.t()
        fl = torch.sigmoid(self.wire_flip).unsqueeze(0)
        return w + fl - 2.0 * w * fl


class CloverUnifiedLightSoundGateOrganism(nn.Module):
    """Single self-contained organism uniting Light (`RGB`), Sound (`16 kHz`), and `{AND, OR, XOR}` Gates."""

    def __init__(self, n_gate_in: int = 8, n_gate_out: int = 19, depth: int = 6, width: int = 3040):
        super().__init__()
        self.senses = SelfGroundedWaveSenses(n_light_spikes=8, n_sound_spikes=8, n_gate_pins=n_gate_in)
        self.gates = PureAndOrXorGateCore(n_in=n_gate_in, n_out=n_gate_out, depth=depth, width=width)

    @torch.no_grad()
    def forward_discrete_all_three(self, rgb: torch.Tensor, wav: torch.Tensor) -> torch.Tensor:
        """100% discrete spike -> discrete wire/XOR switchboard -> discrete `{AND, OR, XOR}` gates!"""
        self.eval()
        sp_l, sp_s = self.senses.encode_spikes(rgb, wav, hard=True)
        pins = self.senses.route_to_gate_pins(torch.cat([sp_l, sp_s], dim=-1), hard=True)
        return self.gates.predict_discrete_bits(pins)


def save_organism_npz_no_pickle(organism: CloverUnifiedLightSoundGateOrganism, path: str) -> Dict[str, int]:
    """Saves both continuous learned parameters AND snapped discrete `{0..15}` uint8 gate LUTs (`0` pickle!)."""
    arrays: Dict[str, np.ndarray] = {}
    float_params = 0
    discrete_bytes = 0

    for k, v in organism.senses.state_dict().items():
        if k in ("wire_router", "wire_flip"):
            continue
        arr = v.detach().to(torch.float16).cpu().numpy()
        arrays[f"senses.{k}"] = arr
        float_params += arr.size

    # Switchboard snaps to 8 uint8 wire indices + 8 uint8 polarity bits (`16` bytes total!)
    arrays["switchboard.wire_idx"] = organism.senses.wire_router.argmax(dim=-1).detach().to(torch.uint8).cpu().numpy()
    arrays["switchboard.wire_flip"] = (organism.senses.wire_flip > 0.0).detach().to(torch.uint8).cpu().numpy()
    discrete_bytes += 16

    # Gate Core snaps to pure uint8 gate op IDs (`0..15`) + uint16 wire indices (`ZERO` floats needed at inference!)
    for l in range(organism.gates.depth):
        op_u8 = organism.gates.gate_logits[l].argmax(dim=-1).detach().to(torch.uint8).cpu().numpy()
        ia_u16 = getattr(organism.gates, f"ia_{l}").detach().to(torch.uint16).cpu().numpy()
        ib_u16 = getattr(organism.gates, f"ib_{l}").detach().to(torch.uint16).cpu().numpy()
        arrays[f"gates.op_l{l}"] = op_u8
        arrays[f"gates.ia_l{l}"] = ia_u16
        arrays[f"gates.ib_l{l}"] = ib_u16
        discrete_bytes += op_u8.nbytes + ia_u16.nbytes + ib_u16.nbytes

    np.savez_compressed(path, **arrays)
    _ = np.load(path, allow_pickle=False)
    return {
        "sensory_float16_params": int(float_params),
        "sensory_float16_bytes": int(float_params * 2),
        "snapped_gate_core_bytes": int(discrete_bytes),
        "total_gate_nodes": int(organism.gates.depth * organism.gates.width),
    }

