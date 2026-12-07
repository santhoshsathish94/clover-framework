"""Piece 8.1 — Injection-Safe SSH Host Provisioner & Vendor-Neutral GPU/CPU Topology Planner.

Allows any user on any client machine (laptop, desktop, Chromebook) to paste an SSH connection
string (`ssh -p 11966 root@89.92.37.93`, `ssh k3`, `ubuntu@host`) in the Clover Web UI:
  1. `parse_ssh_target_0b`: Parses SSH commands safely into validated fields while hard-blocking
     OpenSSH option injection (`-oProxyCommand`, `-oLocalCommand`, `-F`, `-J`, `-R`, `-D`, or
     leading-dash hostnames).
  2. `plan_optimal_topology_0b`: Maps Clover's 5 senses (`Judge` Brain, `See` Vision/OCR,
     `Hear` Ear, `Speak` Voice, and `0B` `Act` Spine) onto **any** discovered hardware — from
     CPU-only or a single 8–12 GB GPU up to 1×/2×/4×/8× 24–192 GB NVIDIA CUDA or AMD ROCm nodes.
  3. `SSHHostManager`: Probes remote hardware over SSH, provisions or attaches to the remote
     Clover runtime, and manages a local-only `127.0.0.1` SSH tunnel.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import ipaddress
import json
import os
from pathlib import Path
import queue
import re
import secrets
import shlex
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Callable, Iterator
import urllib.request

_VALID_USER_RE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_.-]{0,63}$")
_VALID_HOST_RE = re.compile(
    r"^(?:[A-Za-z0-9](?:[A-Za-z0-9._-]{0,251}[A-Za-z0-9])?|[A-Za-z0-9]|\[[0-9a-fA-F:]+\])$"
)
_DISALLOWED_SSH_FLAGS = frozenset(
    {"-o", "-F", "-J", "-W", "-R", "-D", "-S", "-w", "-b", "-c", "-e", "-m", "-B", "-I", "-PKCS11Provider"}
)


@dataclass(frozen=True)
class SSHTarget:
    host: str
    user: str = ""
    port: int | None = None
    identity_file: str = ""
    uses_ssh_config_alias: bool = False

    @property
    def effective_port(self) -> int:
        return 22 if self.port is None else self.port

    @property
    def destination(self) -> str:
        return f"{self.user}@{self.host}" if self.user else self.host


@dataclass(frozen=True)
class GPUDeviceInfo:
    index: int
    name: str
    vram_total_mib: int
    vram_free_mib: int
    vendor: str = "nvidia"  # "nvidia" | "amd"


@dataclass(frozen=True)
class DiscoveredHardware:
    hostname: str
    os_arch: str
    cpu_cores: int
    ram_total_gib: float
    ram_avail_gib: float
    disk_free_gib: float
    gpu_vendor: str  # "nvidia" | "amd" | "none"
    gpus: tuple[GPUDeviceInfo, ...] = ()
    existing_gateway_port: int = 0
    existing_models: tuple[str, ...] = ()
    existing_worker_ports: tuple[int, ...] = ()
    existing_studio_port: int = 0
    host_fingerprint: str = ""


def select_trusted_endpoints_0b(
    proc_records: list[dict[str, Any]],
    *,
    expected_uid: int = 0,
    preferred_gateway_port: int = 8790,
) -> dict[str, Any]:
    """Deterministically rank trusted gateway & per-GPU worker ports (`0B`, Opus 5.5 F4).

    Rules:
      - Only processes owned by `expected_uid` whose command explicitly runs `gateway.py` or
        `clover_hg_serve.py` are eligible to receive a bearer API key.
      - Untrusted fallback ports (`8000`, `8090`) are probed ONLY with an empty header (`""`),
        never with a secret bearer key.
      - Regardless of `ps` output ordering, `gateway.py` (`preferred_gateway_port`) always beats
        individual `clover_hg_serve.py` worker ports (`8791..8799`), and individual worker ports
        are returned sorted in `worker_ports` so Multi-Agent Constellation can pin Subagents to
        distinct GPUs.
    """
    gateway_ports: list[int] = []
    worker_ports: list[int] = []

    for rec in proc_records:
        if int(rec.get("uid", -1)) != expected_uid:
            continue
        cmd = str(rec.get("cmdline", ""))
        port = int(rec.get("port", 0))
        if not (1 <= port <= 65535):
            continue
        if "gateway.py" in cmd:
            if port not in gateway_ports:
                gateway_ports.append(port)
        elif "clover_hg_serve.py" in cmd:
            if port not in worker_ports:
                worker_ports.append(port)

    worker_ports.sort()
    if preferred_gateway_port in gateway_ports:
        gateway_ports = [
            preferred_gateway_port,
            *[p for p in gateway_ports if p != preferred_gateway_port],
        ]

    ordered_trusted = [*gateway_ports, *[p for p in worker_ports if p not in gateway_ports]]
    unauthenticated_fallbacks = [
        p for p in (preferred_gateway_port, 8791, 8090, 8000) if p not in ordered_trusted
    ]
    return {
        "trusted_ports": ordered_trusted,
        "gateway_candidates": gateway_ports,
        "worker_ports": worker_ports,
        "unauthenticated_fallbacks": unauthenticated_fallbacks,
    }


@dataclass(frozen=True)
class TopologyPlan:
    meets_minimum: bool
    tier_id: str
    tier_title: str
    brain_model: str
    vision_ocr_model: str
    ear_model: str
    voice_model: str
    router_model: str
    estimated_brain_tok_s: str
    total_vram_gib: float
    device_assignments: tuple[dict[str, str], ...]
    warnings: tuple[str, ...] = ()


def get_minimum_and_scaling_requirements_0b() -> dict[str, Any]:
    """Return opinionated Primary Recommended, Multi-GPU Parallelism, and Minimal Local/Phone tiers."""
    return {
        "opinionated_recommendations": {
            "primary_recommended": {
                "badge": "★ Recommended Primary Setup",
                "title": "1× 24 GB GPU (RTX 4090 / RTX 3090 / L4) — or 2× 24 GB for Full-Duplex",
                "cost_hint": "~$0.28–$0.39/hr rented via SSH, or 1 local 24 GB workstation GPU",
                "summary": "The sweet spot for Clover AI System: runs all 5 senses at full interactive speed without paying for idle cluster GPUs.",
                "what_you_get": [
                    "Qwen4-35B-A3B-HG4 Coordinator Brain at 115–155 tok/s (0.32 ms prefix snapshot)",
                    "Qwen2.5-VL Live Vision + PaddleOCR-VL-1.6 (0.9B) scanned PDF/table OCR",
                    "Qwen2.5-Omni / Whisper-v3-turbo + NatureLM-HG4 direct sound & bioacoustic understanding + Kokoro-82M multilingual voice",
                    "FLUX.2 image & Wan 2.2 video generation + Model2Vec 5-language router + 100% of 0B exact proofs",
                ],
                "duplex_upgrade_note": "Add a 2nd 24 GB GPU (2× 4090 / 48 GB) if you want zero stream contention while streaming live camera + direct audio during long 35B generations.",
            },
            "parallelism_scale_out": {
                "badge": "⚡ Multi-GPU Parallelism & Scale-Out",
                "title": "4× to 8×+ GPUs (4×/8× RTX 3090 / 4090, A100, H100, H200, B200, MI300X)",
                "summary": "Ideal for parallel multi-agent SWE constellations, zero-swap media generation, or 120B–2.8T frontier escalation.",
                "what_you_get": [
                    "Dedicated parallel GPUs so Qwen4-35B-A3B-HG4 Brain, Qwen2.5-VL Vision, Qwen2.5-Omni + NatureLM-HG4 Audio, and FLUX.2 / Wan 2.2 run simultaneously with zero queueing",
                    "32–256+ clubbed concurrent streams (1,226–10,288 tok/s aggregate throughput)",
                    "4-GPU Nemotron-120B-HG4 (68.5 tok/s) or 8-GPU Kimi-K3.1-Pro 2.8T deep escalation",
                ],
                "honest_note": "Not needed for solo single-stream chat — 1× or 2× 24 GB already delivers full single-user token speed at 4×–8× lower hourly cost.",
            },
            "minimal_local_setup": {
                "badge": "💻📱 Minimal Local Setup (Laptop & Phone)",
                "title": "Laptop (16 GB RAM CPU or 8–12 GB GPU) & Phone Browser",
                "summary": "Zero cloud cost for exact 0B tools, digital documents, and lightweight local use — with clear limits vs. a 24 GB GPU host.",
                "what_you_get": [
                    "Instant (<15 ms) 0B Exact BigInt Math, Rational Linear Solver, CSP Scheduler, Conformal Forecaster & Python AST",
                    "0B born-digital PDF & HTML extraction + local 0B JEPA camera focus + /direct slash tools",
                    "Compact LFM3-Omni-2B-HG4 / Qwen3.5-9B-HG4 on 8–12 GB laptop GPUs; 0 GB phone RAM when using phone browser as client",
                ],
                "what_you_miss": [
                    "No Qwen4-35B-A3B-HG4 high-speed reasoning (35B on CPU is ~3.5 tok/s vs 115–155 tok/s on 1× 4090)",
                    "No Qwen2.5-VL live scene understanding or PaddleOCR-VL-1.6 GPU table/handwriting OCR",
                    "No Qwen2.5-Omni / Whisper-v3-turbo + NatureLM-HG4 direct sound understanding or FLUX.2 / Wan 2.2 GPU media generation",
                    "No 128K long-context KV cache or parallel multi-GPU sub-agent execution",
                ],
            },
        },
        "minimum_floor": {
            "cpu_only": "8+ CPU cores, 16+ GB RAM, 25+ GB free disk (runs LFM3-Omni-2B-HG4 + Kokoro-82M + Moonshine + PP-OCRv4 + all 0B tools)",
            "entry_gpu": "1x 8–12 GB GPU (NVIDIA CUDA or AMD ROCm), 16+ GB RAM, 35+ GB disk (runs Qwen3-8B-HG4 / LFM3-2B-HG4 + 5-sense converters)",
        },
        "scaling_tiers": [
            {
                "hardware": "1x 16–24 GB GPU (RTX 3090 / 4080 / 4090 / L4 / A10G)",
                "what_runs": "Qwen4-35B-A3B-HG4 + Qwen2.5-VL + PaddleOCR-VL-1.6 + Qwen2.5-Omni / Whisper-v3-turbo + NatureLM-HG4 + Kokoro-82M",
                "benefit": "75–155 tok/s single-GPU 5-sense workstation (~$0.25–$0.40/hr)",
            },
            {
                "hardware": "2x 24 GB GPUs or 1x 48 GB GPU (2x 4090 / 2x 3090 / L40S / A6000)",
                "what_runs": "GPU 0: Uninterrupted Qwen4-35B-A3B-HG4 Brain (128K KV) | GPU 1: Qwen2.5-VL + Qwen2.5-Omni / NatureLM-HG4 + FLUX.2 / Wan 2.2",
                "benefit": "Zero stream contention: live vision, direct audio & media never pause Brain tokens",
            },
            {
                "hardware": "4x 24 GB GPUs or 1x 80+ GB GPU (4x 3090 / 4x 4090 / A100 / H100 / MI300X)",
                "what_runs": "Dedicated GPUs for Qwen4-35B-A3B-HG4 Workers + Qwen2.5-VL + Qwen2.5-Omni / NatureLM-HG4 + FLUX.2 / Wan 2.2",
                "benefit": "All specialist organs hot in VRAM simultaneously with parallel SWE subagents",
            },
            {
                "hardware": "8x 24+ GB GPUs (8x 3090 / 8x 4090 / 8x H200 / 8x B200 / 8x MI300X)",
                "what_runs": "4-GPU Nemotron-120B-HG4 + 4-GPU Specialist Constellation (or 8-GPU Kimi-K3.1-Pro 2.8T on H200/B200/MI300X)",
                "benefit": "Zero-swap multi-user team cluster (up to 256+ clubbed streams)",
            },
        ],
    }


def list_local_ssh_keys(ssh_dir: Path | None = None) -> list[str]:
    """Return safe filenames (never secret contents) of candidate private keys in `~/.ssh`."""
    base = (ssh_dir or (Path.home() / ".ssh")).resolve()
    if not base.is_dir():
        return []
    skip = {"config", "known_hosts", "known_hosts.old", "authorized_keys", "environment"}
    out: list[str] = []
    for p in sorted(base.iterdir()):
        if not p.is_file() or p.name in skip or p.name.endswith(".pub") or p.name.startswith("."):
            continue
        out.append(p.name)
    return out


def _ssh_config_aliases(ssh_dir: Path | None = None) -> set[str]:
    cfg = (ssh_dir or (Path.home() / ".ssh")) / "config"
    if not cfg.is_file():
        return set()
    aliases: set[str] = set()
    try:
        for line in cfg.read_text(encoding="utf-8", errors="ignore").splitlines():
            stripped = line.strip()
            if stripped.lower().startswith("host ") and "*" not in stripped and "?" not in stripped:
                for tok in stripped.split()[1:]:
                    aliases.add(tok)
    except OSError:
        pass
    return aliases


def _resolve_safe_identity_file(raw_key: str, ssh_dir: Path | None = None) -> str:
    if not raw_key.strip():
        return ""
    base = (ssh_dir or (Path.home() / ".ssh")).resolve()
    expanded = Path(os.path.expanduser(raw_key.strip()))
    cand = expanded.resolve() if expanded.is_absolute() else (base / raw_key.strip()).resolve()
    if cand.parent != base or not cand.is_file() or cand.name.endswith(".pub"):
        raise ValueError(
            f"SSH identity key must be an existing private key directly inside {base}: {raw_key!r}"
        )
    return str(cand)


def parse_ssh_target_0b(
    raw_input: str,
    *,
    key_name: str = "",
    ssh_dir: Path | None = None,
) -> SSHTarget:
    """Safely parse a pasted SSH command or `user@host[:port]` string without option injection."""
    cleaned = (raw_input or "").strip()
    if not cleaned:
        raise ValueError("SSH target cannot be empty")
    if any(ch in cleaned for ch in ("\n", "\r", "\x00", ";", "&", "|", "`", "$")):
        raise ValueError("Invalid shell metacharacter in SSH connection string")

    tokens = shlex.split(cleaned, posix=True)
    if not tokens:
        raise ValueError("SSH target cannot be empty")
    if tokens[0] in ("ssh", "ssh.exe"):
        tokens = tokens[1:]

    port: int | None = None
    user = ""
    inline_key = ""
    dest_token = ""

    idx = 0
    while idx < len(tokens):
        tok = tokens[idx]
        # Block any dangerous OpenSSH options (`-oProxyCommand=...`, `-F`, `-J`, etc.)
        for bad_prefix in _DISALLOWED_SSH_FLAGS:
            if tok == bad_prefix or (len(bad_prefix) == 2 and tok.startswith(bad_prefix)):
                raise ValueError(f"Disallowed SSH option {tok!r} for security")

        if tok == "-p":
            if idx + 1 >= len(tokens):
                raise ValueError("Missing port number after -p")
            port = int(tokens[idx + 1])
            idx += 2
        elif tok.startswith("-p") and len(tok) > 2 and tok[2:].isdigit():
            port = int(tok[2:])
            idx += 1
        elif tok == "-l":
            if idx + 1 >= len(tokens):
                raise ValueError("Missing username after -l")
            user = tokens[idx + 1]
            idx += 2
        elif tok == "-i":
            if idx + 1 >= len(tokens):
                raise ValueError("Missing key path after -i")
            inline_key = tokens[idx + 1]
            idx += 2
        elif tok in ("-L", "-q", "-v", "-vv", "-N", "-T", "-4", "-6"):
            # Ignore user's `-L <spec>` cleanly; Clover manages its own safe 127.0.0.1 tunnel
            idx += 2 if tok == "-L" else 1
        elif tok.startswith("-"):
            raise ValueError(f"Unsupported SSH flag: {tok!r}")
        else:
            if not dest_token:
                dest_token = tok
                idx += 1
            else:
                raise ValueError(f"Unexpected extra positional argument in SSH string: {tok!r}")

    if not dest_token:
        raise ValueError("Missing SSH host in connection string")

    if "@" in dest_token:
        u_part, h_part = dest_token.rsplit("@", 1)
        user = u_part
    else:
        h_part = dest_token

    # Support `user@host:11966` shorthand (when not bracketed IPv6)
    if ":" in h_part and not h_part.startswith("[") and h_part.count(":") == 1:
        host_only, port_s = h_part.split(":", 1)
        if port_s.isdigit():
            h_part = host_only
            port = int(port_s)

    if h_part.startswith("-") or not _VALID_HOST_RE.fullmatch(h_part):
        raise ValueError(f"Invalid SSH hostname: {h_part!r}")
    if user and (user.startswith("-") or not _VALID_USER_RE.fullmatch(user)):
        raise ValueError(f"Invalid SSH username: {user!r}")
    if port is not None and not (1 <= port <= 65535):
        raise ValueError(f"SSH port out of range (1..65535): {port}")

    chosen_key = _resolve_safe_identity_file(key_name or inline_key, ssh_dir=ssh_dir)
    is_alias = (h_part in _ssh_config_aliases(ssh_dir=ssh_dir)) and (port is None)
    return SSHTarget(
        host=h_part,
        user=user,
        port=port,
        identity_file=chosen_key,
        uses_ssh_config_alias=is_alias,
    )


def plan_optimal_topology_0b(hw: DiscoveredHardware) -> TopologyPlan:
    """Deterministically map Clover's 5 senses onto ANY discovered CPU / single-GPU / multi-GPU host."""
    warnings: list[str] = []
    gpus = sorted(hw.gpus, key=lambda g: (-g.vram_total_mib, g.index))
    n_gpus = len(gpus)
    total_vram_gib = round(sum(g.vram_total_mib for g in gpus) / 1024.0, 2)
    max_single_gib = round((gpus[0].vram_total_mib / 1024.0), 2) if gpus else 0.0

    if hw.disk_free_gib < 25.0:
        warnings.append(
            f"Low free disk ({hw.disk_free_gib:.1f} GiB < 25 GiB recommended); large model downloads may fail."
        )

    # Case 0: CPU-only host (e.g. Hetzner k3 or cloud CPU VM)
    if n_gpus == 0:
        if hw.cpu_cores < 4 or hw.ram_total_gib < 12.0:
            return TopologyPlan(
                meets_minimum=False,
                tier_id="insufficient_cpu",
                tier_title="Below Minimum Spec (Needs >= 8 CPU / 16 GiB RAM or >= 8 GiB GPU)",
                brain_model="none",
                vision_ocr_model="pp-ocrv4-rapidocr-onnx",
                ear_model="moonshine-base-en-int8",
                voice_model="kokoro-82m-onnx-v1.0",
                router_model="potion-multilingual-128m",
                estimated_brain_tok_s="0 tok/s",
                total_vram_gib=0.0,
                device_assignments=(),
                warnings=("Host has no GPU and < 12 GiB RAM.", *warnings),
            )
        brain_m = (
            "clover-35b-a3b"
            if (hw.ram_total_gib >= 48.0 and "clover-35b-a3b" in hw.existing_models)
            else "lfm3-omni-2b"
        )
        est = "3.5–8 tok/s (35B CPU)" if brain_m == "clover-35b-a3b" else "25–40 tok/s (2B CPU SIMD)"
        return TopologyPlan(
            meets_minimum=True,
            tier_id="cpu_host_tier",
            tier_title=f"CPU Host Mode ({hw.cpu_cores} Cores, {hw.ram_total_gib:.0f} GiB RAM)",
            brain_model=brain_m,
            vision_ocr_model="pp-ocrv4-rapidocr-onnx",
            ear_model="moonshine-base-en-int8",
            voice_model="kokoro-82m-onnx-v1.0",
            router_model="potion-multilingual-128m",
            estimated_brain_tok_s=est,
            total_vram_gib=0.0,
            device_assignments=(
                {
                    "device": f"CPU ({hw.cpu_cores} cores)",
                    "role": f"0B Deterministic Spine + {brain_m} + Kokoro-82M + Moonshine + PP-OCRv4 + Model2Vec",
                },
            ),
            warnings=tuple(warnings),
        )

    # Case 1: Entry GPU (8 - 15.5 GiB single GPU, e.g. RTX 3060 12GB, T4 16GB tight)
    if n_gpus == 1 and max_single_gib < 15.5:
        meets = max_single_gib >= 7.5
        return TopologyPlan(
            meets_minimum=meets,
            tier_id="entry_1gpu",
            tier_title=f"Compact Single-GPU Tier (1x {gpus[0].name}, {max_single_gib:.1f} GiB)",
            brain_model="lfm3-omni-2b" if max_single_gib < 10.0 else "qwen3-8b-hg4",
            vision_ocr_model="pp-ocrv4-rapidocr-onnx",
            ear_model="parakeet-tdt-0.6b-v3-onnx",
            voice_model="kokoro-82m-onnx-v1.0",
            router_model="potion-multilingual-128m",
            estimated_brain_tok_s="110–190 tok/s",
            total_vram_gib=total_vram_gib,
            device_assignments=(
                {
                    "device": f"GPU {gpus[0].index} ({gpus[0].name}, {max_single_gib:.1f} GiB)",
                    "role": "Compact HG4 Coordinator Brain (0.83–4.4 GiB) + KV Cache",
                },
                {
                    "device": f"Host CPU ({hw.cpu_cores} cores)",
                    "role": "0B Truth/Math Spine + PP-OCRv4 + Parakeet-0.6B + Kokoro-82M + Model2Vec",
                },
            ),
            warnings=tuple(warnings),
        )

    # Case 2: Single 16–36 GiB GPU (e.g. 1x RTX 4080 16GB, 1x RTX 3090/4090 24GB, 1x RTX 5090 32GB, L4)
    if n_gpus == 1 and max_single_gib < 44.0:
        use_35b = max_single_gib >= 22.5
        brain_m = "qwen4-35b-a3b-hg4" if use_35b else "qwen3.5-27b-hg4"
        ocr_m = "paddleocr-vl-1.6-0.9b" if max_single_gib >= 18.0 else "pp-ocrv4-rapidocr-onnx"
        if use_35b and max_single_gib < 25.0:
            warnings.append(
                "35B-HG4 + PaddleOCR-VL-1.6 uses ~23.6 / 24.0 GiB on 1x 24 GB GPU; switch to 27B-HG4 (13.4 GiB) for >64K long context or add a 2nd GPU for zero stream contention."
            )
        return TopologyPlan(
            meets_minimum=True,
            tier_id="single_24gb_all_in_one",
            tier_title=f"Single-GPU 5-Sense Workstation (1x {gpus[0].name}, {max_single_gib:.1f} GiB)",
            brain_model=brain_m,
            vision_ocr_model=ocr_m,
            ear_model="parakeet-tdt-0.6b-v3-onnx",
            voice_model="kokoro-82m-onnx-v1.0",
            router_model="potion-multilingual-128m",
            estimated_brain_tok_s="110–155 tok/s" if use_35b else "70–95 tok/s",
            total_vram_gib=total_vram_gib,
            device_assignments=(
                {
                    "device": f"GPU {gpus[0].index} ({gpus[0].name}, {max_single_gib:.1f} GiB)",
                    "role": f"Co-resident {brain_m} + {ocr_m}",
                },
                {
                    "device": f"Host CPU ({hw.cpu_cores} cores)",
                    "role": "0B Truth/Math Spine + Parakeet-TDT-0.6B-v3 + Kokoro-82M + Model2Vec",
                },
            ),
            warnings=tuple(warnings),
        )

    # Case 3: Single Large Datacenter GPU (48–192 GiB: L40S, A6000, A100-80G, H100, H200, B200, MI300X)
    if n_gpus == 1 and max_single_gib >= 44.0:
        brain_m = "nemotron-3.5-super-vl-120b-hg4" if max_single_gib >= 72.0 else "qwen4-35b-a3b-hg4"
        return TopologyPlan(
            meets_minimum=True,
            tier_id="single_large_vram_gpu",
            tier_title=f"Large-VRAM Single-GPU Host (1x {gpus[0].name}, {max_single_gib:.1f} GiB)",
            brain_model=brain_m,
            vision_ocr_model="paddleocr-vl-1.6-0.9b",
            ear_model="parakeet-tdt-0.6b-v3-onnx",
            voice_model="kokoro-82m-onnx-v1.0",
            router_model="potion-multilingual-128m",
            estimated_brain_tok_s="53–165 tok/s solo / 280–1,040 clubbed",
            total_vram_gib=total_vram_gib,
            device_assignments=(
                {
                    "device": f"GPU {gpus[0].index} ({gpus[0].name}, {max_single_gib:.1f} GiB)",
                    "role": f"{brain_m} + PaddleOCR-VL-1.6 + Large 128K–262K KV Cache",
                },
                {
                    "device": f"Host CPU ({hw.cpu_cores} cores)",
                    "role": "0B Truth/Math Spine + Parakeet-TDT-0.6B-v3 + Kokoro-82M + Model2Vec",
                },
            ),
            warnings=tuple(warnings),
        )

    # Case 4: 2–3 GPUs (Personal Full-Duplex Zero-Contention Sweet Spot, including heterogeneous mixes!)
    if n_gpus in (2, 3):
        g0, g1 = gpus[0], gpus[1]
        assignments = [
            {
                "device": f"GPU {g0.index} ({g0.name}, {g0.vram_total_mib/1024:.1f} GiB)",
                "role": "Dedicated Uninterrupted Coordinator Brain (Qwen3.6-35B-A3B-HG4 + 128K KV)",
            },
            {
                "device": f"GPU {g1.index} ({g1.name}, {g1.vram_total_mib/1024:.1f} GiB)",
                "role": "Dedicated Full-Duplex Senses (Qwen3.5-27B Vision + PaddleOCR-VL-1.6 + Parakeet-0.6B + Kokoro-82M)",
            },
        ]
        if n_gpus == 3:
            g2 = gpus[2]
            assignments.append(
                {
                    "device": f"GPU {g2.index} ({g2.name}, {g2.vram_total_mib/1024:.1f} GiB)",
                    "role": "Dedicated Formal Verifier / Specialist Petal (Goedel-Prover-V2-32B-HG4)",
                }
            )
        return TopologyPlan(
            meets_minimum=True,
            tier_id=f"duplex_{n_gpus}gpu_sweet_spot",
            tier_title=f"Full-Duplex {n_gpus}-GPU Studio ({total_vram_gib:.0f} GiB Total VRAM, Zero Stream Contention)",
            brain_model="qwen4-35b-a3b-hg4",
            vision_ocr_model="paddleocr-vl-1.6-0.9b",
            ear_model="parakeet-tdt-0.6b-v3-onnx",
            voice_model="kokoro-82m-onnx-v1.0",
            router_model="potion-multilingual-128m",
            estimated_brain_tok_s="155 tok/s uninterrupted Brain + parallel Vision/Audio",
            total_vram_gib=total_vram_gib,
            device_assignments=tuple(assignments),
            warnings=tuple(warnings),
        )

    # Case 5: 4+ GPUs (Specialist Constellation + 120B / 2.8T Escalation!)
    assignments_4p = [
        {
            "device": f"GPU {gpus[0].index} ({gpus[0].name}, {gpus[0].vram_total_mib/1024:.1f} GiB)",
            "role": "Fast Cycle-1 Coordinator Brain (Qwen3.6-35B-A3B-HG4, 155 tok/s)",
        },
        {
            "device": f"GPU {gpus[1].index} ({gpus[1].name}, {gpus[1].vram_total_mib/1024:.1f} GiB)",
            "role": "Multimodal Vision & Document Engine (Qwen3.5-27B-HG4 + PaddleOCR-VL-1.6 + V-JEPA 2.1)",
        },
        {
            "device": f"GPU {gpus[2].index} ({gpus[2].name}, {gpus[2].vram_total_mib/1024:.1f} GiB)",
            "role": "Formal Math & Code Specialist (Goedel-Prover-V2-32B-HG4)",
        },
        {
            "device": f"GPU {gpus[3].index} ({gpus[3].name}, {gpus[3].vram_total_mib/1024:.1f} GiB)",
            "role": "Duplex Multilingual Voice & Ear (Parakeet-0.6B + IndicConformer-600M + Kokoro-82M)",
        },
    ]
    if n_gpus >= 8:
        esc_devs = ", ".join(str(g.index) for g in gpus[4:8])
        esc_role = (
            "Kimi-K3.1-Pro 2.8T HG4/K31H All-VRAM"
            if total_vram_gib >= 1050.0
            else "4-GPU Pipeline-Sharded Nemotron-120B-HG4 Deep Escalation (68.5 tok/s)"
        )
        assignments_4p.append({"device": f"GPUs {esc_devs}", "role": esc_role})
        if len(gpus) > 8:
            extra_devs = ", ".join(str(g.index) for g in gpus[8:])
            assignments_4p.append(
                {"device": f"GPUs {extra_devs}", "role": "Horizontal Multi-Instance Clubbing Pool"}
            )
    elif n_gpus > 4:
        extra_devs = ", ".join(str(g.index) for g in gpus[4:])
        assignments_4p.append(
            {"device": f"GPUs {extra_devs}", "role": "Horizontal Multi-User Clubbing Replicas"}
        )

    return TopologyPlan(
        meets_minimum=True,
        tier_id=f"constellation_{n_gpus}gpu",
        tier_title=f"{n_gpus}-GPU Specialist Constellation ({total_vram_gib:.0f} GiB Total VRAM)",
        brain_model="qwen4-35b-a3b-hg4",
        vision_ocr_model="paddleocr-vl-1.6-0.9b",
        ear_model="parakeet-tdt-0.6b-v3-onnx",
        voice_model="kokoro-82m-onnx-v1.0",
        router_model="potion-multilingual-128m",
        estimated_brain_tok_s="155 tok/s solo / 1,226–10,288 tok/s multi-stream",
        total_vram_gib=total_vram_gib,
        device_assignments=tuple(assignments_4p),
        warnings=tuple(warnings),
    )


_REMOTE_PROBE_PY = r"""
import json, os, platform, shutil, subprocess, urllib.request

gpus = []
gpu_vendor = "none"
if shutil.which("nvidia-smi"):
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,name,memory.total,memory.free", "--format=csv,noheader,nounits"],
            text=True, timeout=8
        ).strip()
        for line in out.splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 4:
                gpus.append({"index": int(parts[0]), "name": parts[1], "vram_total_mib": int(parts[2]), "vram_free_mib": int(parts[3]), "vendor": "nvidia"})
        if gpus:
            gpu_vendor = "nvidia"
    except Exception:
        pass
elif shutil.which("rocm-smi"):
    gpu_vendor = "amd"

mem_total_kib = 0
mem_avail_kib = 0
try:
    for ln in open("/proc/meminfo"):
        if ln.startswith("MemTotal:"):
            mem_total_kib = int(ln.split()[1])
        elif ln.startswith("MemAvailable:"):
            mem_avail_kib = int(ln.split()[1])
except Exception:
    pass

probe_dir = "/workspace" if os.path.isdir("/workspace") else ("/mnt/nvme1" if os.path.isdir("/mnt/nvme1") else "/")
disk_free = shutil.disk_usage(probe_dir).free / (1024 ** 3)

gw_port = 0
gw_models = []
gw_key_present = False
worker_ports = []
studio_port = 0
host_fp = ""
try:
    import hashlib
    for fp_cand in ("/etc/ssh/ssh_host_ed25519_key.pub", "/etc/ssh/ssh_host_rsa_key.pub", "/etc/machine-id"):
        if os.path.isfile(fp_cand):
            raw_fp = open(fp_cand, "rb").read().strip()
            if raw_fp:
                host_fp = "sha256:" + hashlib.sha256(raw_fp).hexdigest()[:32]
                break
except Exception:
    pass

# Trusted UID-verified discovery across gateway.py, clover_hg_serve.py, and :8080 Studio Daemon
try:
    import re as _re
    my_uid = os.geteuid() if hasattr(os, "geteuid") else 0
    ps_out = subprocess.check_output(["pgrep", "-af", "gateway.py|clover_hg_serve.py|web_studio_server"], text=True, timeout=4)
    gw_cands = []
    wk_cands = []
    api_keys = []
    for kpath in ("/root/.clover/gateway_key", "/workspace/.clover_gateway_key", "/mnt/nvme1/clover-autohost/.clover_gateway_key"):
        if os.path.isfile(kpath):
            try:
                st = os.stat(kpath)
                if st.st_uid == my_uid:
                    kv = open(kpath, "r", encoding="utf-8").read().strip()
                    if kv and kv not in api_keys:
                        api_keys.append(kv)
                        gw_key_present = True
            except Exception:
                pass
    api_keys.append("")
    for line in ps_out.splitlines():
        parts = line.split(None, 1)
        if not parts:
            continue
        pid_s = parts[0]
        try:
            if os.stat(f"/proc/{pid_s}").st_uid != my_uid:
                continue
        except Exception:
            continue
        m = _re.search(r"--port\s+(\d+)", line)
        if not m:
            continue
        p_num = int(m.group(1))
        if "web_studio_server" in line:
            studio_port = p_num
        elif "gateway.py" in line:
            if p_num not in gw_cands:
                gw_cands.append(p_num)
        elif "clover_hg_serve.py" in line and p_num != 8796:
            if p_num not in wk_cands:
                wk_cands.append(p_num)
    wk_cands.sort()
    if 8790 in gw_cands:
        gw_cands = [8790, *[p for p in gw_cands if p != 8790]]
    trusted_ports = [*gw_cands, *[p for p in wk_cands if p not in gw_cands]]
    for cand_p in trusted_ports:
        for kcand in api_keys:
            try:
                hdrs = {"Authorization": f"Bearer {kcand}"} if kcand else {}
                req = urllib.request.Request(f"http://127.0.0.1:{cand_p}/v1/models", headers=hdrs)
                resp = json.loads(urllib.request.urlopen(req, timeout=2.5).read())
                data_models = [m["id"] for m in resp.get("data", [])]
                if data_models:
                    gw_port = cand_p
                    gw_models = data_models
                    break
            except Exception:
                pass
        if gw_port:
            break
    # Untrusted fallbacks are probed ONLY without secret bearer headers!
    if not gw_port:
        for fallback_p in (8790, 8791, 8090, 8000):
            if fallback_p in trusted_ports:
                continue
            try:
                req = urllib.request.Request(f"http://127.0.0.1:{fallback_p}/v1/models")
                resp = json.loads(urllib.request.urlopen(req, timeout=2.0).read())
                data_models = [m["id"] for m in resp.get("data", [])]
                if data_models:
                    gw_port = fallback_p
                    gw_models = data_models
                    break
            except Exception:
                pass
    for wp in wk_cands:
        for kcand in api_keys:
            try:
                hdrs = {"Authorization": f"Bearer {kcand}"} if kcand else {}
                req = urllib.request.Request(f"http://127.0.0.1:{wp}/v1/models", headers=hdrs)
                if urllib.request.urlopen(req, timeout=1.5).status == 200:
                    worker_ports.append(wp)
                    break
            except Exception:
                pass
except Exception:
    pass

print("CLOVER_PROBE_JSON:" + json.dumps({
    "hostname": platform.node(),
    "os_arch": f"{platform.system()} {platform.machine()}",
    "cpu_cores": os.cpu_count() or 1,
    "ram_total_gib": round(mem_total_kib / (1024 * 1024), 2),
    "ram_avail_gib": round(mem_avail_kib / (1024 * 1024), 2),
    "disk_free_gib": round(disk_free, 2),
    "gpu_vendor": gpu_vendor,
    "gpus": gpus,
    "existing_gateway_port": gw_port,
    "existing_models": gw_models,
    "existing_worker_ports": worker_ports,
    "existing_studio_port": studio_port,
    "host_fingerprint": host_fp,
    "gw_key_present": gw_key_present,
}))
"""


def _pick_free_local_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


_CGNAT_TAILSCALE_NET = ipaddress.ip_network("100.64.0.0/10")
_NAT64_WELL_KNOWN_NET = ipaddress.ip_network("64:ff9b::/96")
_NAT64_LOCAL_NET = ipaddress.ip_network("64:ff9b:1::/48")


def _discover_local_interface_ips() -> set[str]:
    """Best-effort discovery of this host's own interface IPs so tenants can never SSH back into `k3`."""
    ips: set[str] = {"127.0.0.1", "::1"}
    try:
        hname = socket.gethostname()
        for info in socket.getaddrinfo(hname, None):
            raw = str(info[4][0]).split("%", 1)[0]
            try:
                ip_obj = ipaddress.ip_address(raw)
                ips.add(str(ip_obj))
                if isinstance(ip_obj, ipaddress.IPv6Address) and ip_obj.ipv4_mapped is not None:
                    ips.add(str(ip_obj.ipv4_mapped))
            except ValueError:
                pass
    except Exception:
        pass
    for probe_dest in (("8.8.8.8", 80, socket.AF_INET), ("2001:4860:4860::8888", 80, socket.AF_INET6)):
        s_tmp: socket.socket | None = None
        try:
            s_tmp = socket.socket(probe_dest[2], socket.SOCK_DGRAM)
            s_tmp.connect((probe_dest[0], probe_dest[1]))
            own_ip = str(s_tmp.getsockname()[0]).split("%", 1)[0]
            ips.add(str(ipaddress.ip_address(own_ip)))
        except Exception:
            pass
        finally:
            if s_tmp is not None:
                try:
                    s_tmp.close()
                except Exception:
                    pass
    return ips


def _check_tenant_ip_allowed(
    ip_obj: ipaddress.IPv4Address | ipaddress.IPv6Address,
    *,
    blocked_ips: set[str],
) -> None:
    """Hard-block non-global, loopback, RFC1918, link-local, CGNAT/Tailscale, IPv4-mapped, NAT64, and admin-reserved IPs."""
    if isinstance(ip_obj, ipaddress.IPv6Address):
        if ip_obj in _NAT64_WELL_KNOWN_NET or ip_obj in _NAT64_LOCAL_NET:
            raise PermissionError(f"NAT64 translation prefix is disallowed in tenant SSH mode: {ip_obj}")
        if ip_obj.ipv4_mapped is not None:
            _check_tenant_ip_allowed(ip_obj.ipv4_mapped, blocked_ips=blocked_ips)
            if str(ip_obj) in blocked_ips:
                raise PermissionError(f"Target SSH host {ip_obj} is reserved by server policy.")
            return
        if ip_obj.sixtofour is not None:
            _check_tenant_ip_allowed(ip_obj.sixtofour, blocked_ips=blocked_ips)
        if ip_obj.teredo is not None:
            _check_tenant_ip_allowed(ip_obj.teredo[0], blocked_ips=blocked_ips)
            _check_tenant_ip_allowed(ip_obj.teredo[1], blocked_ips=blocked_ips)

    if isinstance(ip_obj, ipaddress.IPv4Address) and ip_obj in _CGNAT_TAILSCALE_NET:
        raise PermissionError(f"CGNAT / Tailscale address range (100.64.0.0/10) is disallowed: {ip_obj}")

    if (
        not ip_obj.is_global
        or ip_obj.is_loopback
        or ip_obj.is_private
        or ip_obj.is_link_local
        or ip_obj.is_multicast
        or ip_obj.is_reserved
        or ip_obj.is_unspecified
    ):
        raise PermissionError(f"Non-public / internal IP address is disallowed in tenant SSH mode: {ip_obj}")

    if str(ip_obj) in blocked_ips:
        raise PermissionError(f"Target SSH host {ip_obj} is reserved by server policy.")


class SSHHostManager:
    """Thread-safe manager for SSH host probing, streaming Clover provisioning, and dual `127.0.0.1` tunneling."""

    def __init__(
        self,
        *,
        ssh_dir: Path | None = None,
        isolated_tenant_mode: bool = False,
        blocked_hosts: set[str] | frozenset[str] | None = None,
    ) -> None:
        self.isolated_tenant_mode: bool = bool(isolated_tenant_mode)
        self._ephemeral_tenant_dir: Path | None = None
        if ssh_dir is not None:
            self._ssh_dir = Path(ssh_dir).resolve()
        elif self.isolated_tenant_mode:
            base_t = Path(tempfile.gettempdir()) / "clover_tenant_ssh" / f"tenant_{secrets.token_hex(8)}"
            self._ephemeral_tenant_dir = base_t.resolve()
            self._ssh_dir = self._ephemeral_tenant_dir
        else:
            self._ssh_dir = Path.home() / ".ssh"
        if self.isolated_tenant_mode:
            self._ssh_dir.mkdir(parents=True, exist_ok=True)
            try:
                os.chmod(self._ssh_dir, 0o700)
            except OSError:
                pass
        self._blocked_hosts_raw: set[str] = {
            str(h).strip() for h in (blocked_hosts or set()) if str(h).strip()
        }
        self._lock = threading.Lock()
        self._provision_lock = threading.Lock()
        self._reconnect_lock = threading.Lock()
        self._tunnel_proc: subprocess.Popen[bytes] | None = None
        self._tunnel_argv: list[str] = []
        self._connected_ssh_argv: list[str] = []
        self._remote_api_key: str = ""
        self._remote_sense_key: str = ""
        self._remote_daemon_token: str = ""
        self._remote_human_token: str = ""
        self._validated_connect_ip: str = ""
        self._pinned_destination: str = ""
        self._pinned_fingerprint: str = ""
        self._generation: int = 0
        self._last_reconnect_fail_ts: float = 0.0
        self.local_tunnel_port: int = 0
        self.local_sense_port: int = 0
        self.local_studio_port: int = 0
        self.local_worker_ports: tuple[int, ...] = ()
        self.target: SSHTarget | None = None
        self.hardware: DiscoveredHardware | None = None
        self.plan: TopologyPlan | None = None
        self.status: dict[str, Any] = {
            "phase": "unconfigured",
            "step_index": 0,
            "steps_total": 4,
            "progress_pct": 0,
            "substep": "",
            "message": "Paste an SSH host command to inspect hardware and deploy Clover AI System.",
            "connected": False,
            "logs": [],
        }

    def update_blocked_hosts(self, extra_hosts: set[str] | frozenset[str]) -> None:
        with self._lock:
            for h in extra_hosts:
                s = str(h).strip()
                if s:
                    self._blocked_hosts_raw.add(s)

    def _ensure_tenant_keypair(self) -> Path:
        self._ssh_dir.mkdir(parents=True, exist_ok=True)
        try:
            os.chmod(self._ssh_dir, 0o700)
        except OSError:
            pass
        priv_path = self._ssh_dir / "id_ed25519"
        pub_path = self._ssh_dir / "id_ed25519.pub"
        if not (priv_path.is_file() and pub_path.is_file()):
            for stale in (priv_path, pub_path):
                if stale.exists():
                    try:
                        stale.unlink()
                    except OSError:
                        pass
            subprocess.run(
                [
                    "ssh-keygen",
                    "-q",
                    "-t",
                    "ed25519",
                    "-N",
                    "",
                    "-C",
                    "clover-studio-session",
                    "-f",
                    str(priv_path),
                ],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=15,
                check=True,
            )
        try:
            os.chmod(priv_path, 0o600)
        except OSError:
            pass
        return priv_path

    def get_public_key(self) -> str:
        """Return the `0600` session Ed25519 public key (or derived public key if a custom PEM was uploaded)."""
        with self._lock:
            uploaded_pub = self._ssh_dir / "uploaded_key.pub"
            if uploaded_pub.is_file():
                txt_u = uploaded_pub.read_text(encoding="utf-8", errors="replace").strip()
                if txt_u:
                    return txt_u
            priv = self._ensure_tenant_keypair()
            pub = priv.with_suffix(".pub")
            return pub.read_text(encoding="utf-8", errors="replace").strip()

    @staticmethod
    def _lock_private_key_permissions(key_path: Path) -> None:
        try:
            os.chmod(key_path, 0o600)
        except OSError:
            pass
        if sys.platform == "win32":
            user_dom = (os.environ.get("USERDOMAIN") or "").strip()
            user_nm = (os.environ.get("USERNAME") or "").strip()
            principal = f"{user_dom}\\{user_nm}" if (user_dom and user_nm) else user_nm
            if principal:
                subprocess.run(
                    ["icacls", str(key_path), "/inheritance:r", "/grant:r", f"{principal}:(R,W)"],
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    timeout=8,
                    check=False,
                )

    def set_ephemeral_private_key(self, pem_text: str) -> str:
        """Validate & store an unencrypted SSH private key as `0600` `<ssh_dir>/uploaded_key` (never logged!)."""
        cleaned = (pem_text or "").replace("\r\n", "\n").replace("\r", "\n").strip()
        if not cleaned:
            with self._lock:
                for p in (self._ssh_dir / "uploaded_key", self._ssh_dir / "uploaded_key.pub"):
                    if p.exists():
                        try:
                            p.unlink()
                        except OSError:
                            pass
            return ""
        if len(cleaned) > 32768 or "PRIVATE KEY-----" not in cleaned:
            raise ValueError("Invalid SSH private key format (expected OpenSSH/PEM private key block).")
        normalized_bytes = (cleaned + "\n").encode("utf-8")
        with self._lock:
            self._ssh_dir.mkdir(parents=True, exist_ok=True)
            try:
                os.chmod(self._ssh_dir, 0o700)
            except OSError:
                pass
            tmp_key = self._ssh_dir / f".uploaded_key_{secrets.token_hex(4)}.tmp"
            dest_key = self._ssh_dir / "uploaded_key"
            dest_pub = self._ssh_dir / "uploaded_key.pub"
            try:
                fd = os.open(str(tmp_key), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
                try:
                    os.write(fd, normalized_bytes)
                finally:
                    os.close(fd)
                self._lock_private_key_permissions(tmp_key)
                check_proc = subprocess.run(
                    ["ssh-keygen", "-y", "-f", str(tmp_key)],
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    text=True,
                    timeout=10,
                    check=False,
                )
                pub_line = (check_proc.stdout or "").strip()
                if check_proc.returncode != 0 or not pub_line.startswith(("ssh-", "ecdsa-")):
                    raise ValueError(
                        "Invalid or passphrase-protected SSH private key (provide an unencrypted Ed25519/RSA/ECDSA key)."
                    )
                os.replace(str(tmp_key), str(dest_key))
                self._lock_private_key_permissions(dest_key)
                dest_pub.write_text(pub_line + "\n", encoding="utf-8")
                return "uploaded_key"
            finally:
                if tmp_key.exists():
                    try:
                        tmp_key.unlink()
                    except OSError:
                        pass

    def _validate_isolated_target(self, target: SSHTarget) -> str:
        """Enforce strict SSRF, port, alias, and blocked-host firewall when `isolated_tenant_mode=True`."""
        if not self.isolated_tenant_mode:
            return ""
        if target.uses_ssh_config_alias or target.host in _ssh_config_aliases():
            raise PermissionError("SSH config aliases are disallowed in isolated tenant mode.")
        eff_port = target.effective_port
        if eff_port != 22 and not (1024 <= eff_port <= 65535):
            raise PermissionError(f"Tenant SSH port must be 22 or >= 1024 (got {eff_port}).")
        if target.identity_file:
            cand_id = Path(target.identity_file).resolve()
            if cand_id.parent != self._ssh_dir.resolve() or not cand_id.is_file():
                raise PermissionError("SSH identity file must reside inside isolated tenant SSH directory.")

        raw_host = target.host.strip()
        unbracketed = raw_host[1:-1] if (raw_host.startswith("[") and raw_host.endswith("]")) else raw_host
        host_low = unbracketed.lower()

        with self._lock:
            raw_blocked = set(self._blocked_hosts_raw)
        blocked_names: set[str] = {"localhost", "localhost.localdomain", socket.gethostname().lower()}
        blocked_ips: set[str] = _discover_local_interface_ips()
        for entry in raw_blocked:
            clean_e = entry.strip()
            if not clean_e:
                continue
            if " " in clean_e or "@" in clean_e:
                try:
                    parsed_b = parse_ssh_target_0b(clean_e)
                    clean_e = parsed_b.host
                except Exception:
                    pass
            eb = clean_e[1:-1] if (clean_e.startswith("[") and clean_e.endswith("]")) else clean_e
            try:
                bip = ipaddress.ip_address(eb)
                blocked_ips.add(str(bip))
                if isinstance(bip, ipaddress.IPv6Address) and bip.ipv4_mapped is not None:
                    blocked_ips.add(str(bip.ipv4_mapped))
            except ValueError:
                blocked_names.add(eb.lower())
                try:
                    for binfo in socket.getaddrinfo(eb, None, proto=socket.IPPROTO_TCP):
                        blocked_ips.add(str(ipaddress.ip_address(str(binfo[4][0]).split("%", 1)[0])))
                except Exception:
                    pass

        if host_low in blocked_names:
            raise PermissionError(f"Target SSH host {unbracketed!r} is reserved by server policy.")

        # Direct IP literal check first (zero DNS dependency, catches 127/8, RFC1918, 100.64/10, ::ffff:, 64:ff9b::/96, 80.15.7.37)
        try:
            literal_ip = ipaddress.ip_address(unbracketed)
        except ValueError:
            literal_ip = None

        if literal_ip is not None:
            _check_tenant_ip_allowed(literal_ip, blocked_ips=blocked_ips)
            resolved_ip = str(literal_ip)
            with self._lock:
                self._validated_connect_ip = resolved_ip
            return resolved_ip

        if "." not in unbracketed:
            raise PermissionError(f"Single-label local hostname {unbracketed!r} is disallowed; use a public IP or FQDN.")

        try:
            infos = socket.getaddrinfo(unbracketed, eff_port, proto=socket.IPPROTO_TCP)
        except socket.gaierror as gexc:
            raise ValueError(f"Could not resolve SSH hostname {unbracketed!r}: {gexc}") from gexc
        if not infos:
            raise ValueError(f"SSH hostname {unbracketed!r} returned no IP addresses.")

        validated_v4: list[str] = []
        validated_all: list[str] = []
        for info in infos:
            addr_s = str(info[4][0]).split("%", 1)[0]
            ip_obj = ipaddress.ip_address(addr_s)
            _check_tenant_ip_allowed(ip_obj, blocked_ips=blocked_ips)
            ip_str = str(ip_obj)
            if ip_str not in validated_all:
                validated_all.append(ip_str)
            if isinstance(ip_obj, ipaddress.IPv4Address) and ip_str not in validated_v4:
                validated_v4.append(ip_str)

        resolved_ip = validated_v4[0] if validated_v4 else validated_all[0]
        with self._lock:
            self._validated_connect_ip = resolved_ip
        return resolved_ip

    @property
    def generation(self) -> int:
        with self._lock:
            return self._generation

    def close(self) -> None:
        with self._lock:
            self._stop_tunnel_locked()
            eph = self._ephemeral_tenant_dir
            self._ephemeral_tenant_dir = None
        if eph is not None and eph.is_dir():
            shutil.rmtree(eph, ignore_errors=True)

    def _stop_tunnel_locked(self) -> None:
        self._generation += 1
        if self._tunnel_proc is not None:
            try:
                self._tunnel_proc.terminate()
                self._tunnel_proc.wait(timeout=3)
            except Exception:
                try:
                    self._tunnel_proc.kill()
                except Exception:
                    pass
            self._tunnel_proc = None
        self._tunnel_argv = []
        self._connected_ssh_argv = []
        self._validated_connect_ip = ""
        self.local_tunnel_port = 0
        self.local_sense_port = 0
        self.local_studio_port = 0
        self.local_worker_ports = ()

    def check_tunnel_health(self) -> bool:
        """Verify the SSH tunnel process is alive; auto-respawn across laptop sleep / NAT resets without losing port spec."""
        with self._lock:
            if self._tunnel_proc is not None and self._tunnel_proc.poll() is None:
                return True
            if not self._tunnel_argv or self.local_tunnel_port <= 0:
                return False
            if (time.monotonic() - self._last_reconnect_fail_ts) < 2.5:
                return False

        with self._reconnect_lock:
            with self._lock:
                if self._tunnel_proc is not None and self._tunnel_proc.poll() is None:
                    return True
                if not self._tunnel_argv or self.local_tunnel_port <= 0:
                    return False
                if (time.monotonic() - self._last_reconnect_fail_ts) < 2.5:
                    return False
                saved_argv = list(self._tunnel_argv)
                local_p = self.local_tunnel_port
                rem_key = self._remote_api_key
                gen_at_start = self._generation

            respawn: subprocess.Popen[bytes] | None = None
            try:
                respawn = subprocess.Popen(
                    saved_argv,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                hdrs = {"Authorization": f"Bearer {rem_key}"} if rem_key else {}
                # Vast.ai / RunPod SSH proxy banners can take 4–8s before `-L` port forwards accept traffic!
                for _ in range(45):
                    if respawn.poll() is not None:
                        break
                    try:
                        req = urllib.request.Request(f"http://127.0.0.1:{local_p}/v1/models", headers=hdrs)
                        if urllib.request.urlopen(req, timeout=1.5).status == 200:
                            with self._lock:
                                if self._generation == gen_at_start and self._tunnel_argv:
                                    self._tunnel_proc = respawn
                                    self._last_reconnect_fail_ts = 0.0
                                    self.status["connected"] = True
                                    self.status["phase"] = "ready"
                                    h_lbl = self.hardware.hostname if self.hardware else "remote-host"
                                    self.status["message"] = (
                                        f"Clover AI System READY on {h_lbl} via 127.0.0.1:{local_p}!"
                                    )
                                    return True
                            respawn.terminate()
                            return False
                    except Exception:
                        time.sleep(0.35)
            except Exception:
                pass
            if respawn is not None:
                try:
                    respawn.terminate()
                    respawn.wait(timeout=2)
                except Exception:
                    pass

            with self._lock:
                self._tunnel_proc = None
                self._last_reconnect_fail_ts = time.monotonic()
                self.status["connected"] = False
                self.status["phase"] = "disconnected"
                self.status["message"] = "SSH tunnel reconnecting — will retry automatically on next request."
                return False

    def _log(
        self,
        msg: str,
        *,
        progress_pct: int | None = None,
        substep: str | None = None,
        event_cb: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        stamped = f"[{time.strftime('%H:%M:%S')}] {msg}"
        with self._lock:
            logs = list(self.status.get("logs", []))
            logs.append(stamped)
            self.status["logs"] = logs[-40:]
            self.status["message"] = msg
            if progress_pct is not None:
                self.status["progress_pct"] = max(0, min(100, int(progress_pct)))
            if substep is not None:
                self.status["substep"] = substep
            step_idx = int(self.status.get("step_index", 1))
            pct_val = int(self.status.get("progress_pct", 0))
        if event_cb is not None:
            try:
                event_cb(
                    {
                        "type": "STEP_PROGRESS",
                        "step_index": step_idx,
                        "steps_total": 4,
                        "progress_pct": pct_val,
                        "message": msg,
                        "log_line": stamped,
                    }
                )
            except Exception:
                pass

    def _build_ssh_argv_candidates(self, target: SSHTarget) -> list[list[str]]:
        """Build safe `ssh` argv candidates (only passing `-p` when explicitly specified!)."""
        validated_ip = self._validate_isolated_target(target)
        common_opts = [
            "-o",
            "BatchMode=yes",
            "-o",
            "StrictHostKeyChecking=accept-new",
            "-o",
            "ConnectTimeout=10",
        ]
        if target.port is not None:
            common_opts.extend(["-p", str(target.port)])

        if self.isolated_tenant_mode:
            known_hosts_file = str((self._ssh_dir / "known_hosts").resolve())
            raw_orig_host = target.host.strip()
            orig_host_alias = (
                raw_orig_host[1:-1]
                if (raw_orig_host.startswith("[") and raw_orig_host.endswith("]"))
                else raw_orig_host
            )
            connect_ip = validated_ip or self._validated_connect_ip
            tenant_isolation_opts = [
                "-F",
                "/dev/null",
                "-o",
                "IdentitiesOnly=yes",
                "-o",
                "IdentityAgent=none",
                "-o",
                f"UserKnownHostsFile={known_hosts_file}",
            ]
            if connect_ip:
                tenant_isolation_opts.extend(["-o", f"HostKeyAlias={orig_host_alias}"])
                connect_dest = f"{target.user}@{connect_ip}" if target.user else connect_ip
            else:
                connect_dest = target.destination
            tenant_isolation_opts.extend(common_opts)
            if target.identity_file:
                return [["ssh", *tenant_isolation_opts, "-i", target.identity_file, "--", connect_dest]]
            key_paths: list[str] = []
            uploaded = self._ssh_dir / "uploaded_key"
            if uploaded.is_file():
                key_paths.append(str(uploaded.resolve()))
            gen_priv = self._ensure_tenant_keypair()
            if str(gen_priv.resolve()) not in key_paths:
                key_paths.append(str(gen_priv.resolve()))
            return [
                ["ssh", *tenant_isolation_opts, "-i", kp, "--", connect_dest]
                for kp in key_paths
            ]

        if target.uses_ssh_config_alias:
            base = ["ssh", *common_opts]
            if target.identity_file:
                base.extend(["-i", target.identity_file])
            return [[*base, "--", target.destination]]

        null_cfg = "NUL" if sys.platform == "win32" else "/dev/null"
        if target.identity_file:
            # User explicitly chose a key -> do NOT enumerate other keys against unknown host
            return [["ssh", "-F", null_cfg, *common_opts, "-i", target.identity_file, "--", target.destination]]

        candidates: list[list[str]] = []
        for kname in list_local_ssh_keys(self._ssh_dir):
            kp = str((self._ssh_dir / kname).resolve())
            candidates.append(["ssh", "-F", null_cfg, *common_opts, "-i", kp, "--", target.destination])
        candidates.append(["ssh", *common_opts, "--", target.destination])
        return candidates

    def _probe_internal(
        self, raw_ssh: str, *, key_name: str = ""
    ) -> tuple[SSHTarget, DiscoveredHardware, TopologyPlan, list[str]]:
        if self.isolated_tenant_mode and key_name:
            if any(sep in key_name for sep in ("/", "\\", "..", ":")):
                raise PermissionError("Path traversal in SSH key_name is disallowed.")
        target = parse_ssh_target_0b(raw_ssh, key_name=key_name, ssh_dir=self._ssh_dir)
        remote_cmd = "python3 -c " + shlex.quote(_REMOTE_PROBE_PY)
        last_err = "SSH connection failed"
        matched_argv: list[str] = []
        probe_data: dict[str, Any] | None = None

        for base_argv in self._build_ssh_argv_candidates(target):
            try:
                proc = subprocess.run(
                    [*base_argv, remote_cmd],
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=18,
                    check=False,
                )
            except Exception as exc:
                last_err = str(exc)
                continue

            marker_line = ""
            for ln in proc.stdout.splitlines():
                if ln.startswith("CLOVER_PROBE_JSON:"):
                    marker_line = ln[len("CLOVER_PROBE_JSON:") :]
                    break
            if marker_line:
                probe_data = json.loads(marker_line)
                matched_argv = base_argv
                break
            last_err = (proc.stderr or proc.stdout or f"exit code {proc.returncode}").strip()[-300:]

        if probe_data is None:
            raise RuntimeError(f"Could not probe {target.destination} — {last_err}")

        gpus = tuple(
            GPUDeviceInfo(
                index=int(g["index"]),
                name=str(g["name"]),
                vram_total_mib=int(g["vram_total_mib"]),
                vram_free_mib=int(g["vram_free_mib"]),
                vendor=str(g.get("vendor", "nvidia")),
            )
            for g in probe_data.get("gpus", [])
        )
        hw = DiscoveredHardware(
            hostname=str(probe_data["hostname"]),
            os_arch=str(probe_data["os_arch"]),
            cpu_cores=int(probe_data["cpu_cores"]),
            ram_total_gib=float(probe_data["ram_total_gib"]),
            ram_avail_gib=float(probe_data["ram_avail_gib"]),
            disk_free_gib=float(probe_data["disk_free_gib"]),
            gpu_vendor=str(probe_data["gpu_vendor"]),
            gpus=gpus,
            existing_gateway_port=int(probe_data.get("existing_gateway_port", 0)),
            existing_models=tuple(str(m) for m in probe_data.get("existing_models", [])),
            existing_worker_ports=tuple(int(p) for p in probe_data.get("existing_worker_ports", [])),
            existing_studio_port=int(probe_data.get("existing_studio_port", 0)),
            host_fingerprint=str(probe_data.get("host_fingerprint", "")),
        )
        plan = plan_optimal_topology_0b(hw)
        return target, hw, plan, matched_argv

    def probe_host(self, raw_ssh: str, *, key_name: str = "") -> dict[str, Any]:
        """Read-only probe: NEVER mutates an already-connected session's active SSH host!"""
        target, hw, plan, _argv = self._probe_internal(raw_ssh, key_name=key_name)
        with self._lock:
            if not self.status.get("connected"):
                self.target = target
                self.hardware = hw
                self.plan = plan
                self.status.update(
                    {
                        "phase": "probed",
                        "step_index": 1,
                        "message": f"Discovered {hw.hostname}: {plan.tier_title}",
                    }
                )
        return {
            "target": asdict(target),
            "hardware": asdict(hw),
            "plan": asdict(plan),
        }

    def provision_and_connect_sync(
        self,
        raw_ssh: str,
        *,
        key_name: str = "",
        event_cb: Callable[[dict[str, Any]], None] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        """Serialized 4-step streaming probe -> detached bootstrap -> sense daemon -> dual `127.0.0.1` SSH tunnel."""
        with self._provision_lock:
            with self._lock:
                self._stop_tunnel_locked()
                self.status = {
                    "phase": "provisioning",
                    "step_index": 1,
                    "steps_total": 4,
                    "progress_pct": 8,
                    "substep": "Probing SSH hardware",
                    "message": "Step 1/4: Probing remote host hardware via SSH...",
                    "connected": False,
                    "logs": [],
                }

            try:
                self._log(
                    "Step 1/4: Probing remote CPU, RAM, NVMe, and GPU topology over SSH...",
                    progress_pct=10,
                    substep="SSH hardware probe",
                    event_cb=event_cb,
                )
                target, hw, plan, base_argv = self._probe_internal(raw_ssh, key_name=key_name)
                if cancel_event is not None and cancel_event.is_set():
                    raise RuntimeError("Provisioning cancelled by user.")
                if not plan.meets_minimum:
                    raise RuntimeError(f"Host does not meet minimum requirements: {plan.tier_title}")
                dest_key = f"{target.destination}:{target.effective_port}"
                with self._lock:
                    if (
                        self._pinned_destination == dest_key
                        and self._pinned_fingerprint
                        and hw.host_fingerprint
                        and hw.host_fingerprint != self._pinned_fingerprint
                    ):
                        raise RuntimeError(
                            f"SSH host identity changed for {dest_key} "
                            f"(expected {self._pinned_fingerprint}, got {hw.host_fingerprint}); refusing relay."
                        )

                with self._lock:
                    self.target = target
                    self.hardware = hw
                    self.plan = plan
                    self.status["step_index"] = 2
                self._log(
                    f"Step 2/4: Preparing Clover runtime on {hw.hostname} ({plan.tier_title})...",
                    progress_pct=22,
                    substep="Checking or starting remote HG4 Brain & Sense daemon",
                    event_cb=event_cb,
                )

                remote_gw_port = hw.existing_gateway_port or 8791
                serve_model = (
                    "qwen4-35b-a3b"
                    if "35b" in plan.brain_model
                    else ("nemotron-3.5-super-vl" if "120b" in plan.brain_model else "lfm3-omni-2b")
                )
                setup_script = _build_remote_attach_or_bootstrap_script(remote_gw_port, serve_model)

                # Stream remote bootstrap stdout line-by-line so HF downloads & model load report live progress!
                proc = subprocess.Popen(
                    [*base_argv, "tr -d '\\r' | python3 -u -"],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    bufsize=1,
                )
                assert proc.stdin is not None and proc.stdout is not None
                proc.stdin.write(setup_script)
                proc.stdin.close()

                line_q: queue.Queue[str | None] = queue.Queue()

                def _stdout_reader(pipe: Any) -> None:
                    try:
                        for raw_line in pipe:
                            line_q.put(raw_line)
                    except Exception:
                        pass
                    finally:
                        line_q.put(None)

                threading.Thread(target=_stdout_reader, args=(proc.stdout,), daemon=True).start()

                remote_info: dict[str, Any] | None = None
                tail_lines: list[str] = []
                last_activity = time.monotonic()

                try:
                    while True:
                        if cancel_event is not None and cancel_event.is_set():
                            raise RuntimeError("Provisioning cancelled by user.")
                        if time.monotonic() - last_activity > 180.0:
                            raise RuntimeError("Remote bootstrap stalled without progress for >180s.")
                        try:
                            raw_ln = line_q.get(timeout=0.5)
                        except queue.Empty:
                            continue
                        if raw_ln is None:
                            break
                        last_activity = time.monotonic()
                        ln = raw_ln.strip()
                        if not ln:
                            continue
                        if ln.startswith("CLOVER_PROGRESS_JSON:"):
                            try:
                                prog = json.loads(ln[len("CLOVER_PROGRESS_JSON:") :])
                                pct = int(prog.get("pct", 35))
                                detail = str(prog.get("detail", "Preparing runtime..."))
                                self._log(
                                    f"Step 2/4: {detail}",
                                    progress_pct=max(22, min(78, pct)),
                                    substep=detail,
                                    event_cb=event_cb,
                                )
                            except Exception:
                                pass
                        elif ln.startswith("CLOVER_READY_JSON:"):
                            remote_info = json.loads(ln[len("CLOVER_READY_JSON:") :])
                        else:
                            tail_lines.append(ln)
                            if len(tail_lines) > 20:
                                tail_lines = tail_lines[-20:]
                    proc.wait(timeout=10)
                finally:
                    if proc.poll() is None:
                        try:
                            proc.terminate()
                            proc.wait(timeout=2)
                        except Exception:
                            try:
                                proc.kill()
                            except Exception:
                                pass

                if remote_info is None:
                    err_tail = "\n".join(tail_lines[-6:]) or f"exit {proc.returncode}"
                    raise RuntimeError(f"Remote provisioning failed: {err_tail[-400:]}")

                actual_remote_port = int(remote_info["gateway_port"])
                remote_key = str(remote_info.get("api_key", ""))
                remote_sense_port = int(remote_info.get("sense_port", 0))
                remote_sense_key = str(remote_info.get("sense_key", ""))
                remote_worker_ports = [
                    int(p) for p in remote_info.get("worker_ports", []) if int(p) != actual_remote_port
                ]
                remote_studio_port = int(remote_info.get("studio_port", 0))
                remote_daemon_token = str(remote_info.get("daemon_token", ""))
                remote_human_token = str(remote_info.get("human_token", ""))

                with self._lock:
                    self.status["step_index"] = 3
                self._log(
                    f"Step 3/4: Verified HG4 Brain (:{actual_remote_port}, workers={len(remote_worker_ports) or 1}, models={remote_info.get('models', [])})"
                    + (f" + Warm Sense Daemon (:{remote_sense_port})" if remote_sense_port else "")
                    + (f" + Host Studio Engine (:{remote_studio_port})" if remote_studio_port else "")
                    + "...",
                    progress_pct=84,
                    substep="Models verified",
                    event_cb=event_cb,
                )

                local_port = _pick_free_local_port()
                local_sense = _pick_free_local_port() if remote_sense_port else 0
                local_studio = _pick_free_local_port() if remote_studio_port else 0
                local_workers = [_pick_free_local_port() for _ in remote_worker_ports]
                dest_idx = base_argv.index("--")
                forward_flags = [
                    "-N",
                    "-o",
                    "ExitOnForwardFailure=yes",
                    "-o",
                    "ServerAliveInterval=15",
                    "-o",
                    "ServerAliveCountMax=3",
                    "-L",
                    f"127.0.0.1:{local_port}:127.0.0.1:{actual_remote_port}",
                ]
                if remote_sense_port and local_sense:
                    forward_flags.extend(
                        ["-L", f"127.0.0.1:{local_sense}:127.0.0.1:{remote_sense_port}"]
                    )
                if remote_studio_port and local_studio:
                    forward_flags.extend(
                        ["-L", f"127.0.0.1:{local_studio}:127.0.0.1:{remote_studio_port}"]
                    )
                for lw, rw in zip(local_workers, remote_worker_ports):
                    forward_flags.extend(["-L", f"127.0.0.1:{lw}:127.0.0.1:{rw}"])
                tunnel_argv = [*base_argv[:dest_idx], *forward_flags, *base_argv[dest_idx:]]

                with self._lock:
                    self.status["step_index"] = 4
                self._log(
                    f"Step 4/4: Opening encrypted SSH tunnel 127.0.0.1:{local_port} -> remote:{actual_remote_port}...",
                    progress_pct=92,
                    substep="Opening local SSH tunnel",
                    event_cb=event_cb,
                )

                tun_proc = subprocess.Popen(
                    tunnel_argv,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                tunnel_ok = False
                hdrs = {"Authorization": f"Bearer {remote_key}"} if remote_key else {}
                for _ in range(35):
                    if tun_proc.poll() is not None:
                        break
                    try:
                        req = urllib.request.Request(
                            f"http://127.0.0.1:{local_port}/v1/models", headers=hdrs
                        )
                        with urllib.request.urlopen(req, timeout=2) as resp:
                            if resp.status == 200:
                                tunnel_ok = True
                                break
                    except Exception:
                        time.sleep(0.35)

                if not tunnel_ok:
                    try:
                        tun_proc.terminate()
                    except Exception:
                        pass
                    raise RuntimeError("SSH tunnel failed to establish")

                worker_endpoints = tuple(
                    f"http://127.0.0.1:{lw}/v1/chat/completions" for lw in local_workers
                )
                studio_endpoint = f"http://127.0.0.1:{local_studio}" if local_studio else ""
                with self._lock:
                    self._tunnel_proc = tun_proc
                    self._tunnel_argv = list(tunnel_argv)
                    self._connected_ssh_argv = list(base_argv)
                    self._remote_api_key = remote_key
                    self._remote_sense_key = remote_sense_key
                    self._remote_daemon_token = remote_daemon_token
                    self._remote_human_token = remote_human_token
                    self._pinned_destination = dest_key
                    if hw.host_fingerprint:
                        self._pinned_fingerprint = hw.host_fingerprint
                    self.local_tunnel_port = local_port
                    self.local_sense_port = local_sense
                    self.local_studio_port = local_studio
                    self.local_worker_ports = tuple(local_workers)
                    self.status.update(
                        {
                            "phase": "ready",
                            "step_index": 4,
                            "progress_pct": 100,
                            "substep": "Ready",
                            "connected": True,
                            "local_tunnel_endpoint": f"http://127.0.0.1:{local_port}/v1/chat/completions",
                            "local_worker_endpoints": list(worker_endpoints),
                            "local_studio_endpoint": studio_endpoint,
                            "remote_studio_port": remote_studio_port,
                            "active_models": remote_info.get("models", []),
                            "selected_brain_model": remote_info.get("selected_brain", plan.brain_model),
                            "message": f"Connected to {hw.hostname} ({plan.tier_title})",
                        }
                    )
                self._log(
                    f"Clover AI System READY on {hw.hostname} via 127.0.0.1:{local_port}!",
                    progress_pct=100,
                    substep="Connected",
                    event_cb=event_cb,
                )
                return {
                    "target": asdict(target),
                    "hardware": asdict(hw),
                    "plan": asdict(plan),
                    "status": self.get_status_snapshot(),
                }
            except Exception as exc:
                err_msg = str(exc)
                with self._lock:
                    self.status["phase"] = "cancelled" if "cancelled" in err_msg.lower() else "error"
                    self.status["connected"] = False
                    self.status["message"] = f"Provisioning error: {err_msg}"
                self._log(f"ERROR: {err_msg}", substep="Failed", event_cb=event_cb)
                raise

    @property
    def remote_api_key(self) -> str:
        with self._lock:
            return self._remote_api_key

    @property
    def remote_daemon_token(self) -> str:
        with self._lock:
            return self._remote_daemon_token

    @property
    def remote_human_token(self) -> str:
        with self._lock:
            return self._remote_human_token

    @property
    def pinned_fingerprint(self) -> str:
        with self._lock:
            return self._pinned_fingerprint

    def get_status_snapshot(self) -> dict[str, Any]:
        self.check_tunnel_health()
        with self._lock:
            snap = dict(self.status)
            if self.hardware is not None:
                snap["hardware"] = asdict(self.hardware)
            if self.plan is not None:
                snap["plan"] = asdict(self.plan)
            if self.target is not None:
                snap["target"] = asdict(self.target)
            return snap

    def invoke_remote_sense(self, sense_op: str, payload: dict[str, Any]) -> dict[str, Any]:
        """Execute `speak`, `hear`, or `see_ocr` via persistent warm sense tunnel (with SSH fallback)."""
        self.check_tunnel_health()
        with self._lock:
            if not self.status.get("connected") or not self._connected_ssh_argv:
                raise RuntimeError("No SSH host connected yet; complete Setup first.")
            base_argv = list(self._connected_ssh_argv)
            sense_port = self.local_sense_port
            sense_key = self._remote_sense_key

        req_json = json.dumps({"op": sense_op, "payload": payload})
        if sense_port > 0:
            try:
                hdrs = {"Content-Type": "application/json"}
                if sense_key:
                    hdrs["X-Clover-Sense-Key"] = sense_key
                http_req = urllib.request.Request(
                    f"http://127.0.0.1:{sense_port}/sense",
                    data=req_json.encode("utf-8"),
                    headers=hdrs,
                    method="POST",
                )
                with urllib.request.urlopen(http_req, timeout=90) as resp:
                    out = json.loads(resp.read().decode("utf-8"))
                    if out.get("ok"):
                        return out
            except Exception:
                pass

        remote_py = _REMOTE_SENSE_WORKER_PY
        remote_sh = (
            "PYBIN=$( [ -x /mnt/nvme1/clover-system-live/venv/bin/python ] && echo /mnt/nvme1/clover-system-live/venv/bin/python "
            "|| ( [ -x /venv/main/bin/python ] && echo /venv/main/bin/python || echo python3 ) ); "
            'exec "$PYBIN" -c ' + shlex.quote(remote_py)
        )
        proc = subprocess.run(
            [*base_argv, remote_sh],
            input=req_json,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=90,
            check=False,
        )
        for ln in proc.stdout.splitlines():
            if ln.startswith("CLOVER_SENSE_OUT:"):
                return json.loads(ln[len("CLOVER_SENSE_OUT:") :])
        err = (proc.stderr or proc.stdout or f"exit {proc.returncode}").strip()[-350:]
        raise RuntimeError(f"Remote {sense_op} execution failed: {err}")

    def invoke_remote_sense_stream(
        self,
        sense_op: str,
        payload: dict[str, Any],
        *,
        timeout: float = 90.0,
    ) -> Iterator[dict[str, Any]]:
        """Stream NDJSON events (`audio_clause`, `perception`, `done`) from `/sense/stream` on `:8794`."""
        self.check_tunnel_health()
        with self._lock:
            if not self.status.get("connected") or not self._connected_ssh_argv:
                raise RuntimeError("No SSH host connected yet; complete Setup first.")
            sense_port = self.local_sense_port
            sense_key = self._remote_sense_key

        if sense_port <= 0:
            res = self.invoke_remote_sense(sense_op, payload)
            for cl in res.get("clauses", ()):
                if isinstance(cl, dict):
                    yield cl
            yield {"event": "done", **res}
            return

        req_json = json.dumps({"op": sense_op, "stream": True, "payload": payload}).encode("utf-8")
        hdrs = {
            "Content-Type": "application/json",
            "Accept": "application/x-ndjson",
        }
        if sense_key:
            hdrs["X-Clover-Sense-Key"] = sense_key
        http_req = urllib.request.Request(
            f"http://127.0.0.1:{sense_port}/sense/stream",
            data=req_json,
            headers=hdrs,
            method="POST",
        )
        with urllib.request.urlopen(http_req, timeout=timeout) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if line:
                    yield json.loads(line)


_REMOTE_SENSE_DAEMON_PY = r"""
import base64, io, json, os, secrets, shutil, subprocess, sys, tempfile, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

for r_cand in (
    "/mnt/nvme1/clover-system-live/repo/clover-ai-system",
    "/workspace/clover-framework/clover-ai-system",
    "/opt/clover-k3/clover-framework/clover-ai-system",
):
    if os.path.isdir(r_cand) and r_cand not in sys.path:
        sys.path.insert(0, r_cand)

MODELS_DIRS = ["/mnt/nvme1/clover-system-live/models", "/workspace/models"]
MDIR = next((d for d in MODELS_DIRS if os.path.isdir(d)), "/tmp/clover-models")
EXPECTED_KEY = os.environ.get("CLOVER_SENSE_KEY", "")
GPU_LOCK = threading.Lock()
CACHE = {}

try:
    from system.canary_ratchet import GpuMediaLeaseManager
    LEASE_MGR = GpuMediaLeaseManager(vram_budget_mb=int(os.environ.get("CLOVER_MEDIA_VRAM_MB", "22500")))
except Exception:
    LEASE_MGR = None

def _evict_cached_pipes(keys_to_drop):
    import gc
    dropped = False
    for k in list(keys_to_drop):
        obj = CACHE.pop(k, None)
        if obj is not None:
            dropped = True
            del obj
    if dropped:
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

def _run_with_lease(model_key, req_mb, fn):
    if LEASE_MGR is None:
        with GPU_LOCK:
            return fn()
    tok_mb = LEASE_MGR.acquire(model_key, req_mb, evict_cb=_evict_cached_pipes, timeout_sec=240.0)
    try:
        return fn()
    finally:
        LEASE_MGR.release(tok_mb)

def _ensure_voice_unlocked():
    if "voice" not in CACHE:
        from system.live_converters import load_live_kokoro_voice_converter
        k_voice = load_live_kokoro_voice_converter(os.path.join(MDIR, "kokoro-82m"))
        try:
            import torch
            from system.multilingual_indic_voice import MultilingualIndicVoiceRouter
            aud_dev = "cuda:1" if (torch.cuda.is_available() and torch.cuda.device_count() >= 2) else ("cuda:0" if torch.cuda.is_available() else "cpu")
            CACHE["voice"] = MultilingualIndicVoiceRouter(kokoro_voice=k_voice, enable_indic_parler=False, device=aud_dev)
        except Exception:
            CACHE["voice"] = k_voice
    return CACHE.get("voice")

def _ensure_direct_sound_unlocked(speaker="Chelsie"):
    if "direct_sound" not in CACHE:
        try:
            import torch
            from system.direct_sound_organ import DirectSoundSenseOrgan
            omni_dev = "cuda:1" if (torch.cuda.is_available() and torch.cuda.device_count() >= 2) else ("cuda:0" if torch.cuda.is_available() else "cpu")
            omni_dir = os.path.join(MDIR, "qwen2.5-omni-thinker-hg4")
            nlm_dir_ds = os.path.join(MDIR, "naturelm-audio-hg4")
            CACHE["direct_sound"] = DirectSoundSenseOrgan(
                device=omni_dev,
                omni_model_dir=omni_dir,
                use_hg4=False,
                enable_talker=False,
                speaker=speaker,
                naturelm_model_dir=nlm_dir_ds,
                naturelm_engine=CACHE.get("naturelm_hg4"),
                ast_classifier=getattr(CACHE.get("gpu_ear"), "ast_pipe", None),
                voice_organ=CACHE.get("voice"),
            )
        except Exception:
            CACHE["direct_sound"] = None
    return CACHE.get("direct_sound")

def _stream_op(op, payload, cancel_ev=None):
    if op == "understand_sound_stream":
        with GPU_LOCK:
            from system.sense_hear_speak import read_wav_pcm_0b
            wav_raw = base64.b64decode(payload["wav_base64"])
            pcm, sr = read_wav_pcm_0b(wav_raw)
            hotwords = list(payload.get("hotwords") or ())
            ctx_hint = str(payload.get("context_hint", ""))
            hear_mode = str(payload.get("hear_mode") or "my_voice").strip().lower()
            style_hint = str(payload.get("style", ""))
            min_cl = int(payload.get("min_clause_chars") or 10)
            max_cl = int(payload.get("max_clause_chars") or 60)
            max_tok = int(payload.get("max_new_tokens") or 160)
            voice_eng = _ensure_voice_unlocked()
            # Zero-Button Unified Attention ('auto') & Meeting Mode: ALWAYS diarize all voices on GPU 3 via MeetingEarHG4Organ
            # without pre-streaming Qwen2.5-Omni TTS so UnifiedAuditoryAttentionManager decides <SILENT_OBSERVE> vs <RESPOND> vs <SOUND_RECALL>!
            meeting_ear = CACHE.get("meeting_ear")
            if meeting_ear is not None and hear_mode in ("auto", "smart", "unified", "meeting_room", "meeting", "zoom", "teams"):
                try:
                    m_out = meeting_ear.listen(
                        pcm,
                        sr,
                        hear_mode="all_sounds",
                        participant_stream_label=str(payload.get("participant_label") or ""),
                        hotwords=tuple(hotwords),
                        language_hint=str(payload.get("language") or ""),
                        speaker_prior=tuple(payload.get("language_prior") or ()),
                        preferred_language=str(payload.get("preferred_language") or ""),
                        session_lang_lock=str(payload.get("session_lang_lock") or ""),
                    )
                    fmt_tr = str(m_out.get("formatted_transcript") or "").strip()
                    sp1_arr = m_out.get("_spoke1_states_f32")
                    sp1_pkt = None
                    if sp1_arr is not None and getattr(sp1_arr, "size", 0) > 0:
                        import numpy as _np_s1
                        arr16 = _np_s1.asarray(sp1_arr, dtype=_np_s1.float16)
                        sp1_pkt = {
                            "modality_id": "spoke1_omni_ear_to_l0",
                            "port": "L0_in",
                            "shape": list(arr16.shape),
                            "rms": float(m_out.get("thalamic_spoke1_rms") or 0.032),
                            "states_f16_b64": base64.b64encode(arr16.tobytes()).decode("ascii"),
                        }
                    yield {
                        "event": "done",
                        "ok": True,
                        "zero_asr": False,
                        "hear_mode": hear_mode,
                        "needs_tools": True,
                        "heard_summary": fmt_tr,
                        "transcript": fmt_tr,
                        "attributed_turns": m_out.get("attributed_turns", []),
                        "speakers_present": m_out.get("speakers_present", []),
                        "action_items": m_out.get("action_items", []),
                        "bioacoustic_events": m_out.get("bioacoustic_events", []),
                        "perceptual_uncertainty": m_out.get("perceptual_uncertainty", {}),
                        "thalamic_spoke1_shape": m_out.get("thalamic_spoke1_shape", []),
                        "thalamic_spoke1_rms": m_out.get("thalamic_spoke1_rms", 0.0),
                        **({"l0_packet": sp1_pkt} if sp1_pkt else {}),
                        "direct_reply": "",
                        "reply_text": "",
                        "clauses_count": 0,
                    }
                    return
                except Exception:
                    pass
            # Qwen2.5-Omni lacks Tamil training: check warm Whisper-v3-turbo (`~90 ms`) for Tamil/Indic script
            # so Tamil utterances route cleanly to Qwen4-35B (`105 tok/s` native Tamil) -> `mms-tts-tam`!
            gpu_ear_st = CACHE.get("gpu_ear")
            if gpu_ear_st is not None and hear_mode != "all_sounds":
                try:
                    import re as _re_ind
                    ear_chk = gpu_ear_st.transcribe_with_telemetry(pcm, sr, extra_hotwords=hotwords)
                    ear_lang = str(ear_chk.get("language") or "").lower().strip()
                    ear_txt = str(ear_chk.get("transcript") or "").strip()
                    if ear_txt and (
                        ear_lang in ("ta", "tamil", "hi", "hindi", "te", "telugu", "ml", "malayalam", "kn", "kannada")
                        or bool(_re_ind.search(r"[\u0900-\u0D7F]", ear_txt))
                    ):
                        yield {
                            "event": "done",
                            "ok": True,
                            "zero_asr": False,
                            "language": ear_lang or "ta",
                            "needs_tools": True,
                            "heard_summary": ear_txt,
                            "transcript": ear_txt,
                            "direct_reply": "",
                            "reply_text": "",
                            "clauses_count": 0,
                            "coordinator_perception_prompt": (
                                f"[Spoken {ear_lang or 'Tamil'} Utterance Heard: {ear_txt}]\n"
                                "Respond naturally, warmly, and concisely in the speaker's exact language (Tamil தமிழ் if Tamil)!"
                            ),
                        }
                        return
                except Exception:
                    pass
            ds_organ = _ensure_direct_sound_unlocked(str(payload.get("speaker") or "Chelsie"))
            if ds_organ is not None and hasattr(ds_organ, "stream_direct_sound_clauses"):
                for evt in ds_organ.stream_direct_sound_clauses(
                    pcm,
                    sr,
                    context_hint=ctx_hint,
                    extra_hotwords=hotwords,
                    hear_mode=hear_mode,
                    voice_organ=voice_eng,
                    style_hint=style_hint,
                    min_clause_chars=min_cl,
                    max_clause_chars=max_cl,
                    max_new_tokens=max_tok,
                    cancel_event=cancel_ev,
                ):
                    yield evt
                return
            # Fallback if Omni weights are still initializing
            fallback_res = _run_op("understand_sound_native", payload)
            yield {"event": "done", **fallback_res}
            return

    if op == "speak_clauses_stream":
        with GPU_LOCK:
            from system.direct_sound_organ import stream_text_clauses_to_voice
            voice_eng = _ensure_voice_unlocked()
            raw_text = str(payload.get("text") or "")
            eff_style = str(payload.get("style", ""))
            spoke2_meta = _project_l39_spoke("spoke2_l39_to_omni_talker", payload.get("l39_out_f16_b64"))
            if spoke2_meta is not None and not eff_style:
                eff_style = "warm, calm, natural prosody" if spoke2_meta["rms"] <= 0.04 else "engaged, expressive clarity"
            for evt in stream_text_clauses_to_voice(
                [raw_text],
                voice_eng,
                min_clause_chars=int(payload.get("min_clause_chars") or 10),
                max_clause_chars=int(payload.get("max_clause_chars") or 60),
                style_hint=eff_style,
                cancel_event=cancel_ev,
            ):
                if spoke2_meta is not None:
                    evt["spoke_used"] = "spoke2_l39_to_omni_talker"
                yield evt
            yield {"event": "done", "ok": True, **({"spoke_used": "spoke2_l39_to_omni_talker"} if spoke2_meta else {})}
            return

    res_single = _run_op(op, payload)
    yield {"event": "done", **res_single}

def _project_l39_spoke(spoke_id, l39_f16_b64):
    if not l39_f16_b64:
        return None
    spokes = CACHE.get("thalamic_spokes") or {}
    entry = spokes.get(spoke_id)
    if entry is None:
        return None
    try:
        import numpy as np
        import torch
        net_sp, dev_sp = entry
        vec = np.frombuffer(base64.b64decode(str(l39_f16_b64)), dtype=np.float16).astype(np.float32)
        if vec.size != 2048 or not np.all(np.isfinite(vec)):
            return None
        with torch.inference_mode():
            t_in = torch.from_numpy(vec.reshape(1, 2048)).to(dev_sp)
            t_out = net_sp(t_in).detach().float().cpu().numpy()[0]
        rms_o = float(np.sqrt(np.mean(t_out.astype(np.float64) ** 2)))
        return {"vec": t_out, "rms": round(rms_o, 5), "dim": int(t_out.size)}
    except Exception:
        return None

def _run_op(op, payload):
    if op in ("ping", "health", "status"):
        spokes = sorted((CACHE.get("thalamic_spokes") or {}).keys())
        return {
            "ok": True,
            "warm_specialists": sorted(k for k in CACHE.keys() if not k.startswith("_")),
            "qwen4_vision_hg8_ready": ("qwen4_vision_hg8" in CACHE),
            "meeting_ear_ready": ("meeting_ear" in CACHE),
            "thalamic_spokes_mounted": spokes,
            "thalamic_spokes_count": len(spokes),
        }

    if op == "encode_qwen4_vision":
        with CACHE.setdefault("_q4vis_lock", threading.Lock()):
            if "qwen4_vision_hg8" not in CACHE:
                from system.qwen4_native_vision import Qwen4NativeVisionHG8Organ
                CACHE["qwen4_vision_hg8"] = Qwen4NativeVisionHG8Organ(dev=0)
            raw_img = base64.b64decode(str(payload["image_base64"]).strip())
            cbox = payload.get("crop_box_norm")
            crop_t = tuple(float(x) for x in cbox) if isinstance(cbox, (list, tuple)) and len(cbox) == 4 else None
            up_f = float(payload.get("upscale_crop") or (2.0 if crop_t else 1.0))
            return CACHE["qwen4_vision_hg8"].encode_image(raw_img, crop_box_norm=crop_t, upscale_crop=up_f)

    if op == "inspect_image_region":
        from PIL import Image
        raw_img = base64.b64decode(str(payload["image_base64"]).strip())
        pil_full = Image.open(io.BytesIO(raw_img)).convert("RGB")
        w0, h0 = pil_full.size
        cbox = payload.get("crop_box_norm") or [0.0, 0.0, 1.0, 1.0]
        x1, y1, x2, y2 = [max(0.0, min(1.0, float(v))) for v in cbox[:4]]
        if x2 <= x1 + 0.02:
            x2 = min(1.0, x1 + 0.25)
        if y2 <= y1 + 0.02:
            y2 = min(1.0, y1 + 0.25)
        px_box = (int(round(x1 * w0)), int(round(y1 * h0)), max(int(round(x1 * w0)) + 8, int(round(x2 * w0))), max(int(round(y1 * h0)) + 8, int(round(y2 * h0))))
        crop_pil = pil_full.crop(px_box)
        if max(crop_pil.size) < 768:
            sc_z = min(3.0, 768.0 / max(1.0, float(max(crop_pil.size))))
            crop_pil = crop_pil.resize((int(round(crop_pil.width * sc_z)), int(round(crop_pil.height * sc_z))), Image.Resampling.BICUBIC)
        buf_c = io.BytesIO()
        crop_pil.save(buf_c, format="PNG")
        crop_bytes = buf_c.getvalue()
        crop_b64 = base64.b64encode(crop_bytes).decode("ascii")
        ocr_res = _run_op("see_ocr", {"file_base64": crop_b64, "page_index": 0})
        vis_pkt = _run_op("encode_qwen4_vision", {"image_base64": crop_b64})
        if isinstance(vis_pkt, dict):
            vis_pkt = {**vis_pkt, "modality_id": "qwen4_vision_zoom_hg8"}
        # Also project via `spoke4_vl3b_to_l0` if mounted so focal zoom carries Gate-L 0.032 RMS state
        sp4 = (CACHE.get("thalamic_spokes") or {}).get("spoke4_vl3b_to_l0")
        sp4_pkt = None
        if sp4 is not None and vis_pkt.get("states_f16_b64"):
            try:
                import numpy as np
                import torch
                from system.thalamic_bus import rms_normalize_states_0b
                net4, dev4 = sp4
                arr_v = np.frombuffer(base64.b64decode(vis_pkt["states_f16_b64"]), dtype=np.float16).astype(np.float32).reshape(-1, 2048)
                with torch.inference_mode():
                    p4 = net4(torch.from_numpy(arr_v).to(dev4)).detach().float().cpu().numpy()
                p4_n = rms_normalize_states_0b(p4, target_rms=0.032)
                sp4_pkt = {
                    "modality_id": "spoke4_vl3b_to_l0",
                    "port": "L0_in",
                    "grid_thw": vis_pkt.get("grid_thw"),
                    "rms": 0.032,
                    "states_f16_b64": base64.b64encode(p4_n.astype(np.float16).tobytes()).decode("ascii"),
                }
            except Exception:
                sp4_pkt = None
        return {
            "ok": True,
            "crop_box_px": list(px_box),
            "upscaled_size": list(crop_pil.size),
            "ocr_text": str(ocr_res.get("text") or "").strip(),
            "qwen4_vision_packet": vis_pkt,
            "spoke4_packet": sp4_pkt,
            "crop_png_base64": crop_b64,
        }

    if op == "set_ear_language_lock":
        m_ear_lk = CACHE.get("meeting_ear")
        if m_ear_lk is not None and hasattr(m_ear_lk, "set_language_lock"):
            return m_ear_lk.set_language_lock(
                str(payload.get("lang_lock") or ""),
                speaker_name=str(payload.get("speaker_name") or ""),
                persist_profile=bool(payload.get("persist_profile", True)),
            )
        return {"ok": True, "session_lang_lock": str(payload.get("lang_lock") or ""), "deferred": True}

    if op == "meeting_listen":
        with GPU_LOCK:
            from system.sense_hear_speak import read_wav_pcm_0b
            wav_raw = base64.b64decode(payload["wav_base64"])
            pcm, sr = read_wav_pcm_0b(wav_raw)
            m_ear = CACHE.get("meeting_ear")
            if m_ear is None:
                import torch
                from system.meeting_ear_organ import MeetingEarHG4Organ
                aud_idx = 1 if (torch.cuda.is_available() and torch.cuda.device_count() >= 2) else 0
                sp1 = (CACHE.get("thalamic_spokes") or {}).get("spoke1_omni_ear_to_l0")
                m_ear = MeetingEarHG4Organ(
                    bundle_dir=os.path.join(MDIR, "meeting-ear-hg4"),
                    device=f"cuda:{aud_idx}" if torch.cuda.is_available() else "cpu",
                    gallery_path=os.path.join(MDIR, "voiceprints.json"),
                    spoke1_bridge=sp1,
                )
                CACHE["meeting_ear"] = m_ear
            out_m = m_ear.listen(
                pcm,
                sr,
                hear_mode=str(payload.get("hear_mode") or "meeting_room"),
                participant_stream_label=str(payload.get("participant_label") or ""),
                hotwords=tuple(payload.get("hotwords") or ()),
                language_hint=str(payload.get("language") or ""),
                speaker_prior=tuple(payload.get("language_prior") or ()),
                preferred_language=str(payload.get("preferred_language") or ""),
                session_lang_lock=str(payload.get("session_lang_lock") or ""),
            )
            sp1_arr = out_m.pop("_spoke1_states_f32", None)
            if sp1_arr is not None and getattr(sp1_arr, "size", 0) > 0:
                import numpy as _np_m1
                arr16 = _np_m1.asarray(sp1_arr, dtype=_np_m1.float16)
                out_m["l0_packet"] = {
                    "modality_id": "spoke1_omni_ear_to_l0",
                    "port": "L0_in",
                    "shape": list(arr16.shape),
                    "rms": float(out_m.get("thalamic_spoke1_rms") or 0.032),
                    "states_f16_b64": base64.b64encode(arr16.tobytes()).decode("ascii"),
                }
            return out_m

    if op == "understand_sound_stream":
        clauses = []
        done_pkt = {"ok": True}
        for evt in _stream_op("understand_sound_stream", payload):
            if evt.get("event") == "audio_clause":
                clauses.append(evt)
            elif evt.get("event") == "done":
                done_pkt = dict(evt)
        done_pkt["clauses"] = clauses
        done_pkt.setdefault("ok", True)
        return done_pkt

    if op == "speak":
        from system.sense_hear_speak import write_wav_pcm16_0b
        from system.v4_frontier_specialists import route_voice_or_singing_0b
        raw_text = str(payload.get("text", ""))
        route = route_voice_or_singing_0b(raw_text, style_hint=str(payload.get("style", "")))
        if route["mode"] == "expressive_pitch_tts" and os.environ.get("CLOVER_ENABLE_QWEN3_TTS", "0") == "1":
            qtts_dir = os.path.join(MDIR, "qwen3-tts-1.7b")
            if os.path.isdir(qtts_dir) or os.environ.get("CLOVER_AUTO_PULL_V4_SPEECH") == "1":
                try:
                    def _do_qtts():
                        if "qwen3_tts" not in CACHE:
                            import torch
                            from transformers import pipeline
                            repo_or_dir = qtts_dir if os.path.isdir(qtts_dir) else "Qwen/Qwen3-TTS-12Hz-1.7B"
                            CACHE["qwen3_tts"] = pipeline("text-to-speech", model=repo_or_dir, torch_dtype=torch.bfloat16, device_map="auto")
                        res_t = CACHE["qwen3_tts"](route["lyrics_or_text"])
                        import numpy as np
                        aud = np.asarray(res_t["audio"], dtype=np.float32).reshape(-1)
                        sr = int(res_t.get("sampling_rate", 24000))
                        wav_b = write_wav_pcm16_0b(aud, sample_rate=sr)
                        return {
                            "ok": True,
                            "converter_id": "qwen3-tts-12hz-1.7b",
                            "clauses_spoken": 1,
                            "sample_rate": sr,
                            "duration_sec": round(aud.size / max(1, sr), 2),
                            "wav_base64": base64.b64encode(wav_b).decode("ascii"),
                        }
                    return _run_with_lease("qwen3_tts", 2600, _do_qtts)
                except Exception:
                    pass
        with GPU_LOCK:
            if "voice" not in CACHE:
                from system.live_converters import load_live_kokoro_voice_converter
                k_voice = load_live_kokoro_voice_converter(os.path.join(MDIR, "kokoro-82m"))
                try:
                    import torch
                    from system.multilingual_indic_voice import MultilingualIndicVoiceRouter
                    aud_dev = "cuda:1" if (torch.cuda.is_available() and torch.cuda.device_count() >= 2) else ("cuda:0" if torch.cuda.is_available() else "cpu")
                    CACHE["voice"] = MultilingualIndicVoiceRouter(kokoro_voice=k_voice, enable_indic_parler=False, device=aud_dev)
                except Exception:
                    CACHE["voice"] = k_voice
            tts_text = route["lyrics_or_text"] or raw_text
            voice_eng = CACHE["voice"]
            spoke2_meta = _project_l39_spoke("spoke2_l39_to_omni_talker", payload.get("l39_out_f16_b64"))
            eff_style = str(payload.get("style", ""))
            if spoke2_meta is not None and not eff_style:
                eff_style = "warm, calm, natural prosody" if spoke2_meta["rms"] <= 0.04 else "engaged, expressive clarity"
            try:
                out = voice_eng.synthesize_clauses(tts_text, style_hint=eff_style)
            except TypeError:
                out = voice_eng.synthesize_clauses(tts_text)
            wav_bytes = write_wav_pcm16_0b(out["audio"], sample_rate=out["sample_rate"])
            return {
                "ok": True,
                "converter_id": out["converter_id"],
                "clauses_spoken": out["clauses_spoken"],
                "sample_rate": out["sample_rate"],
                "duration_sec": round(out["audio_samples"] / max(1, out["sample_rate"]), 2),
                "wav_base64": base64.b64encode(wav_bytes).decode("ascii"),
                **({"spoke_used": "spoke2_l39_to_omni_talker", "spoke2_rms": spoke2_meta["rms"]} if spoke2_meta else {}),
            }

    if op == "understand_sound_native":
        with GPU_LOCK:
            import torch
            from system.sense_hear_speak import read_wav_pcm_0b
            wav_raw = base64.b64decode(payload["wav_base64"])
            pcm, sr = read_wav_pcm_0b(wav_raw)
            aud_dev = "cuda:1" if (torch.cuda.is_available() and torch.cuda.device_count() >= 2) else ("cuda:0" if torch.cuda.is_available() else "cpu")
            omni_dev = "cuda:1" if (torch.cuda.is_available() and torch.cuda.device_count() >= 2) else ("cuda:0" if torch.cuda.is_available() else "cpu")
            hotwords = list(payload.get("hotwords") or ())
            ctx_hint = str(payload.get("context_hint", ""))
            hear_mode = str(payload.get("hear_mode") or "my_voice").strip().lower()
            generate_speech = bool(payload.get("generate_speech", True))
            speaker = str(payload.get("speaker") or "Chelsie")
            allow_world_animals = hear_mode in ("all_sounds", "world_audio")
            if "direct_sound" not in CACHE:
                try:
                    from system.direct_sound_organ import DirectSoundSenseOrgan
                    omni_dir = os.path.join(MDIR, "qwen2.5-omni-thinker-hg4")
                    nlm_dir_ds = os.path.join(MDIR, "naturelm-audio-hg4")
                    CACHE["direct_sound"] = DirectSoundSenseOrgan(
                        device=omni_dev,
                        omni_model_dir=omni_dir,
                        use_hg4=False,
                        enable_talker=False,
                        speaker=speaker,
                        naturelm_model_dir=nlm_dir_ds,
                        naturelm_engine=CACHE.get("naturelm_hg4"),
                        ast_classifier=getattr(CACHE.get("gpu_ear"), "ast_pipe", None),
                    )
                except Exception:
                    CACHE["direct_sound"] = None
            ds_organ = CACHE.get("direct_sound")
            if ds_organ is not None:
                try:
                    u_fn = (
                        getattr(ds_organ, "understand", None)
                        or getattr(ds_organ, "understand_raw_audio", None)
                        or getattr(ds_organ, "understand_sound", None)
                    )
                    if u_fn is not None:
                        try:
                            res = u_fn(
                                pcm,
                                sr,
                                context_hint=ctx_hint,
                                extra_hotwords=hotwords,
                                hear_mode=hear_mode,
                                generate_speech=generate_speech,
                                speaker=speaker,
                            )
                        except TypeError:
                            try:
                                res = u_fn(
                                    pcm,
                                    sr,
                                    context_hint=ctx_hint,
                                    extra_hotwords=hotwords,
                                    hear_mode=hear_mode,
                                )
                            except TypeError:
                                res = u_fn(
                                    pcm, sr, context_hint=ctx_hint, extra_hotwords=hotwords
                                )
                        res_out = dict(res)
                        res_out.setdefault("reply_text", str(res_out.get("direct_reply") or ""))
                        res_out.setdefault("spoken_wav_base64", "")
                        res_out.setdefault(
                            "spoken_sample_rate",
                            24000 if res_out.get("spoken_wav_base64") else 0,
                        )
                        res_out.setdefault("speech_from_internal_states", False)
                        res_out.setdefault("needs_tools", False)
                        return {"ok": True, **res_out}
                except Exception:
                    pass
            # Fallback ONLY if Omni weights are still downloading
            if "gpu_ear" not in CACHE:
                try:
                    from system.multilingual_indic_voice import GpuMultilingualIndicEar
                    CACHE["gpu_ear"] = GpuMultilingualIndicEar(device=aud_dev)
                except Exception:
                    CACHE["gpu_ear"] = None
            if CACHE.get("gpu_ear") is not None:
                ear_res = CACHE["gpu_ear"].transcribe_with_telemetry(
                    pcm, sr, language_hint=str(payload.get("language", "")), extra_hotwords=hotwords
                )
                tr_txt = str(ear_res.get("transcript") or "").strip()
                explicit_bio_ask = any(
                    kw in f"{ctx_hint} {tr_txt}".lower()
                    for kw in ("animal", "bird", "dog", "cat", "bark", "chirp", "meow", "crow", "species")
                )
                bio_d = ear_res.get("bioacoustic") if isinstance(ear_res.get("bioacoustic"), dict) else {}
                use_bio = (allow_world_animals or explicit_bio_ask) and bool(bio_d.get("detected"))
                ev_list = [str(bio_d.get("taxon") or "animal")] if use_bio else []
                return {
                    "ok": True,
                    "hear_mode": "all_sounds" if allow_world_animals else "my_voice",
                    "heard_summary": tr_txt,
                    "transcript": tr_txt,
                    "sound_events": ev_list,
                    "tone_and_emotion": "neutral",
                    "needs_tools": True,
                    "direct_reply": "",
                    "reply_text": "",
                    "spoken_wav_base64": "",
                    "spoken_sample_rate": 0,
                    "speech_from_internal_states": False,
                    **(ear_res if (allow_world_animals or explicit_bio_ask) else {**ear_res, "bioacoustic": {"detected": False}}),
                }
            return {"ok": False, "error": "Direct sound and GPU ear organs still initializing"}

    if op == "hear":
        with GPU_LOCK:
            from system.sense_hear_speak import read_wav_pcm_0b
            wav_raw = base64.b64decode(payload["wav_base64"])
            pcm, sr = read_wav_pcm_0b(wav_raw)
            if "gpu_ear" not in CACHE:
                try:
                    import torch
                    from system.multilingual_indic_voice import GpuMultilingualIndicEar
                    aud_dev = "cuda:1" if (torch.cuda.is_available() and torch.cuda.device_count() >= 2) else ("cuda:0" if torch.cuda.is_available() else "cpu")
                    CACHE["gpu_ear"] = GpuMultilingualIndicEar(device=aud_dev)
                except Exception as _ear_exc:
                    CACHE["gpu_ear"] = None
            if CACHE.get("gpu_ear") is not None:
                hotwords = list(payload.get("hotwords") or ())
                res = CACHE["gpu_ear"].transcribe_with_telemetry(
                    pcm, sr, language_hint=str(payload.get("language", "")), extra_hotwords=hotwords
                )
                return {"ok": True, **res}
            if "ear" not in CACHE:
                from system.live_converters import load_live_sherpa_ear_converter
                pk_dir = os.path.join(MDIR, "parakeet/sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8")
                ms_dir = os.path.join(MDIR, "moonshine/sherpa-onnx-moonshine-base-en-int8")
                if os.path.isdir(pk_dir):
                    CACHE["ear"] = load_live_sherpa_ear_converter(pk_dir, arch="parakeet", license_spdx="CC-BY-4.0")
                else:
                    CACHE["ear"] = load_live_sherpa_ear_converter(ms_dir, arch="moonshine", license_spdx="MIT")
            res = CACHE["ear"].transcribe_with_telemetry(pcm, sr)
            return {"ok": True, **res}

    if op == "bioacoustic_listen":
        with GPU_LOCK:
            import torch
            from system.sense_bioacoustic import classify_bioacoustic_events, extract_bioacoustic_physics_0b
            from system.sense_hear_speak import read_wav_pcm_0b
            wav_raw = base64.b64decode(payload["wav_base64"])
            pcm, sr = read_wav_pcm_0b(wav_raw)
            ast_p = getattr(CACHE.get("gpu_ear"), "ast_pipe", None)
            if ast_p is None and "ast_bio" not in CACHE:
                try:
                    from transformers import pipeline
                    dev_i = 1 if (torch.cuda.is_available() and torch.cuda.device_count() >= 2) else (0 if torch.cuda.is_available() else -1)
                    CACHE["ast_bio"] = pipeline("audio-classification", model="MIT/ast-finetuned-audioset-10-10-0.4593", device=dev_i)
                except Exception:
                    CACHE["ast_bio"] = None
            bio_res = classify_bioacoustic_events(pcm, sr, ast_classifier=ast_p or CACHE.get("ast_bio"), min_animal_score=0.12)
            nlm_dir = os.path.join(MDIR, "naturelm-audio-hg4")
            nlm_out = {}
            if os.path.isfile(os.path.join(nlm_dir, "llama_merged_hg4.hgpack")):
                try:
                    if "naturelm_hg4" not in CACHE:
                        for mp in ("/workspace/clover-framework/clover-ai-system/src/models/media", "/workspace/clover-ai-system/src/models/media"):
                            if os.path.isdir(mp) and mp not in sys.path:
                                sys.path.insert(0, mp)
                        from convert_naturelm_audio_hg4 import NatureLMAudioHG4Engine
                        dev_i = 1 if (torch.cuda.is_available() and torch.cuda.device_count() >= 2) else 0
                        CACHE["naturelm_hg4"] = NatureLMAudioHG4Engine(nlm_dir, dev=dev_i)
                    q_s = str(payload.get("question") or "Caption the audio, using the common name for any animal species.\n<AudioHere>")
                    nlm_out = CACHE["naturelm_hg4"].analyze_animal_audio(pcm, sr, query=q_s, max_new_tokens=96)
                except Exception as _nlm_e:
                    nlm_out = {"naturelm_error": str(_nlm_e)[:180]}
            # Project bioacoustic physics + NatureLM states through `spoke3_naturelm_to_l0` (`4096 -> 2048` @ `0.032` RMS)!
            sp3_pkt = None
            sp3_entry = (CACHE.get("thalamic_spokes") or {}).get("spoke3_naturelm_to_l0")
            if sp3_entry is not None:
                try:
                    import numpy as np
                    from system.thalamic_bus import rms_normalize_states_0b
                    net3, dev3 = sp3_entry
                    ac_d = bio_res.get("acoustics") or extract_bioacoustic_physics_0b(pcm, sr)
                    feat_vec = np.zeros((4, 4096), dtype=np.float32)
                    vals = [
                        float(ac_d.get("f0_median_hz") or 0.0) / 2000.0,
                        float(ac_d.get("spectral_centroid_hz") or 0.0) / 4000.0,
                        float(ac_d.get("rms_energy") or 0.0),
                        float(ac_d.get("zero_crossing_rate") or 0.0),
                    ]
                    for r_i, v_f in enumerate(vals):
                        feat_vec[r_i, r_i * 64 : (r_i + 1) * 64] = v_f
                    with torch.inference_mode():
                        out3 = net3(torch.from_numpy(feat_vec).to(dev3)).detach().float().cpu().numpy()
                    out3_n = rms_normalize_states_0b(out3, target_rms=0.032)
                    sp3_pkt = {
                        "modality_id": "spoke3_naturelm_to_l0",
                        "port": "L0_in",
                        "shape": list(out3_n.shape),
                        "rms": 0.032,
                        "states_f16_b64": base64.b64encode(out3_n.astype(np.float16).tobytes()).decode("ascii"),
                    }
                except Exception:
                    sp3_pkt = None
            return {
                "ok": True,
                "acoustics": bio_res.get("acoustics") or extract_bioacoustic_physics_0b(pcm, sr),
                "bioacoustic": bio_res,
                **({"l0_packet": sp3_pkt} if sp3_pkt else {}),
                **nlm_out,
            }

    if op == "see_ocr":
        with GPU_LOCK:
            if "ocr" not in CACHE:
                from system.live_converters import load_live_paddleocr_vl_converter, load_live_rapidocr_vision_converter
                pvl_dir = os.path.join(MDIR, "paddleocr-vl-1.6")
                if os.path.isdir(pvl_dir):
                    CACHE["ocr"] = load_live_paddleocr_vl_converter(pvl_dir)
                else:
                    CACHE["ocr"] = load_live_rapidocr_vision_converter(os.path.join(MDIR, "rapidocr-ppocrv4"))
            raw_bytes = base64.b64decode(payload["file_base64"])
            conv = CACHE["ocr"]
            if "page_indices" in payload and isinstance(payload["page_indices"], list):
                pages_out = {str(int(pidx)): conv.ocr_page(raw_bytes, int(pidx)) for pidx in payload["page_indices"]}
                return {"ok": True, "converter_id": conv.manifest.converter_id, "pages": pages_out}
            page_idx = int(payload.get("page_index", 0))
            txt = conv.ocr_page(raw_bytes, page_idx)
            return {"ok": True, "converter_id": conv.manifest.converter_id, "text": txt}

    if op in ("see_describe", "see_image", "live_omni_see"):
        # Clover v4 Co-Resident Pixel Vision (`Qwen2.5-VL-3B-Instruct`, Apache-2.0, pre-warmed on GPU 2!)
        def _do_vlm():
            import torch
            from PIL import Image
            from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
            t0 = time.perf_counter()
            if "vlm" not in CACHE:
                vlm_dir = os.path.join(MDIR, "qwen2.5-vl-3b")
                repo_id = vlm_dir if os.path.isdir(vlm_dir) else "Qwen/Qwen2.5-VL-3B-Instruct"
                vlm_proc = AutoProcessor.from_pretrained(repo_id, min_pixels=256 * 28 * 28, max_pixels=1280 * 28 * 28)
                vlm_mod = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                    repo_id,
                    torch_dtype=torch.bfloat16,
                    device_map={"": 0},
                ).eval()
                CACHE["vlm"] = (vlm_mod, vlm_proc)
            vlm_mod, vlm_proc = CACHE["vlm"]
            prompt = str(
                payload.get("prompt")
                or "Look at the whole reality of this scene first — the full environment, primary subject (e.g. the whole tree & canopy, sky & weather conditions, animal, or person and what they are doing), and how things connect — before noting smaller secondary details."
            )
            max_new = max(64, min(420, int(payload.get("max_tokens", 340) or 340)))
            raw_img = base64.b64decode(str(payload["image_base64"]).strip())
            pil_im = Image.open(io.BytesIO(raw_img)).convert("RGB")
            if max(pil_im.size) > 1280:
                scale = 1280.0 / float(max(pil_im.size))
                pil_im = pil_im.resize((max(28, int(pil_im.width * scale)), max(28, int(pil_im.height * scale))), Image.Resampling.BICUBIC)
            msgs = [{
                "role": "user",
                "content": [
                    {"type": "image", "image": pil_im},
                    {"type": "text", "text": prompt},
                ],
            }]
            text_in = vlm_proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            inputs = vlm_proc(text=[text_in], images=[pil_im], padding=True, return_tensors="pt").to(vlm_mod.device)
            with torch.inference_mode():
                gen_ids = vlm_mod.generate(**inputs, max_new_tokens=max_new, do_sample=False)
            trimmed = gen_ids[0][inputs.input_ids.shape[1]:]
            ans = vlm_proc.decode(trimmed, skip_special_tokens=True).strip()
            vis_pkt = None
            if bool(payload.get("include_l0_packet", False)):
                try:
                    vis_pkt = _run_op("encode_qwen4_vision", {"image_base64": str(payload["image_base64"]).strip()})
                except Exception:
                    vis_pkt = None
            return {
                "ok": True,
                "converter_id": "qwen4-vision-hg8+qwen2.5-vl-3b" if vis_pkt else "qwen2.5-vl-3b-instruct",
                "model_id": "Qwen/Qwen2.5-VL-3B-Instruct",
                "description": str(ans),
                **({"l0_packet": vis_pkt} if isinstance(vis_pkt, dict) and vis_pkt.get("ok") else {}),
                "duration_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            }
        with CACHE.setdefault("_vlm_lock", threading.Lock()):
            return _do_vlm()

    if op == "generate_image":
        # Clover v4 Zero-PyTorch Native C11+CUDA `libhg_media_engine.so` (`FLUX.2-klein-4B-HG`, 5.76 GiB, ~3.4s 1024x1024)
        def _do_img():
            import ctypes
            import numpy as np
            from PIL import Image
            from tokenizers import Tokenizer
            t0 = time.perf_counter()
            f2_dir = os.path.join(MDIR, "flux2-klein-4b-hg")
            media_so = next((p for p in (
                "/workspace/clover-ai-system/src/models/media/libhg_media_engine.so",
                "/workspace/clover-framework/clover-ai-system/src/models/media/libhg_media_engine.so",
                "/mnt/nvme1/clover-system-live/repo/clover-ai-system/src/models/media/libhg_media_engine.so",
            ) if os.path.isfile(p)), "")
            if os.path.isdir(f2_dir) and media_so:
                if "hg_flux2" not in CACHE:
                    accel_so = next((p for p in ("/workspace/hg-cache/bin/libhg_cuda_accel.so", "/mnt/nvme1/clover-system-live/hg-cache/bin/libhg_cuda_accel.so") if os.path.isfile(p)), "")
                    if accel_so:
                        ctypes.CDLL(accel_so, mode=ctypes.RTLD_GLOBAL)
                    lib = ctypes.CDLL(media_so)
                    lib.hg_flux2_init.argtypes = [ctypes.c_char_p, ctypes.c_int]
                    lib.hg_flux2_init.restype = ctypes.c_int
                    lib.hg_flux2_generate_rgb_u8.argtypes = [
                        ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int,
                        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint64,
                        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_uint8),
                        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
                    ]
                    lib.hg_flux2_generate_rgb_u8.restype = ctypes.c_int
                    rc = lib.hg_flux2_init(f2_dir.encode("utf-8"), 0)
                    if rc != 0:
                        raise RuntimeError(f"hg_flux2_init failed: {rc}")
                    tok = Tokenizer.from_file(os.path.join(f2_dir, "tokenizer", "tokenizer.json"))
                    CACHE["hg_flux2"] = (lib, tok)
                lib, tok = CACHE["hg_flux2"]
                w = (max(512, min(1024, int(payload.get("width", 1024)))) // 16) * 16
                h = (max(512, min(1024, int(payload.get("height", 1024)))) // 16) * 16
                chat_text = f"<|im_start|>user\n{payload['prompt']}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
                ids = tok.encode(chat_text, add_special_tokens=False).ids[:512]
                vlen = len(ids)
                arr_ids = (ctypes.c_int * 512)(*(ids + [151643] * (512 - vlen)))
                out_rgb = np.zeros((h, w, 3), dtype=np.uint8)
                te_ms, dit_ms, vae_ms = ctypes.c_double(), ctypes.c_double(), ctypes.c_double()
                seed_u64 = int(payload.get("seed", int(time.time_ns() & 0xFFFFFFFFFFFF)))
                spoke5_meta = _project_l39_spoke("spoke5_l39_to_flux2", payload.get("l39_out_f16_b64"))
                if spoke5_meta is not None and hasattr(lib, "hg_flux2_set_l39_cond_bias"):
                    try:
                        lib.hg_flux2_set_l39_cond_bias.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.c_float]
                        lib.hg_flux2_set_l39_cond_bias.restype = ctypes.c_int
                        v4096 = spoke5_meta["vec"]
                        b7680 = np.zeros(7680, dtype=np.float32)
                        b7680[:4096] = v4096
                        b7680[4096:] = v4096[:3584]
                        lib.hg_flux2_set_l39_cond_bias(b7680.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), ctypes.c_float(0.15))
                    except Exception:
                        pass
                rc = lib.hg_flux2_generate_rgb_u8(
                    arr_ids, 512, vlen, h, w, int(payload.get("steps", 4)), seed_u64,
                    None, out_rgb.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                    ctypes.byref(te_ms), ctypes.byref(dit_ms), ctypes.byref(vae_ms),
                )
                if rc != 0:
                    raise RuntimeError(f"hg_flux2_generate_rgb_u8 failed: {rc}")
                buf = io.BytesIO()
                Image.fromarray(out_rgb).save(buf, format="PNG")
                return {
                    "ok": True,
                    "model_id": "FLUX.2-klein-4B-HG8-16R",
                    "engine": "native-hg-c11-cuda",
                    "te_ms": round(te_ms.value, 1),
                    "dit_ms": round(dit_ms.value, 1),
                    "vae_ms": round(vae_ms.value, 1),
                    "png_base64": base64.b64encode(buf.getvalue()).decode("ascii"),
                    **({"spoke_used": "spoke5_l39_to_flux2"} if spoke5_meta else {}),
                    "duration_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                }
            raise RuntimeError("Native HG FLUX.2-klein-4B model directory or libhg_media_engine.so not found")
        with GPU_LOCK:
            return _do_img()

    if op == "generate_video":
        # Clover v4 Full-GPU-Resident Native HG `Wan 2.2 TI2V-5B-HG` (UMT5-HG4 + WanDiT-HG8 on `libhg_cuda_accel.so`, ZERO CPU offload!)
        def _do_vid():
            import torch
            from diffusers.utils import export_to_video
            t0 = time.perf_counter()
            wan_hg_dir = os.path.join(MDIR, "wan22-ti2v-5b-hg")
            for mp in ("/workspace/clover-ai-system/src/models/media", "/workspace/clover-framework/clover-ai-system/src/models/media"):
                if os.path.isdir(mp) and mp not in sys.path:
                    sys.path.insert(0, mp)
            vid_dev = 1 if torch.cuda.device_count() >= 2 else 0
            if "vid_pipe_hg" not in CACHE:
                from hg_media_pack_and_run import load_wan22_hg_pipeline
                CACHE["vid_pipe_hg"] = load_wan22_hg_pipeline(wan_hg_dir, dev=vid_dev)
            fps = int(payload.get("fps", 24))
            dur_s = max(1.0, min(5.0, float(payload.get("duration_sec", 2.0))))
            n_frames = max(17, min(81, ((int(round(dur_s * fps)) - 1) // 4) * 4 + 1))
            spoke7_meta = _project_l39_spoke("spoke7_l39_to_wan22", payload.get("l39_out_f16_b64"))
            with torch.inference_mode():
                vid_kwargs = dict(
                    height=int(payload.get("height", 480)),
                    width=int(payload.get("width", 832)),
                    num_frames=n_frames,
                    num_inference_steps=int(os.environ.get("CLOVER_VIDEO_STEPS", "12")),
                    guidance_scale=5.0,
                )
                pipe_v = CACHE["vid_pipe_hg"]
                if spoke7_meta is not None and hasattr(pipe_v, "encode_prompt"):
                    try:
                        p_emb, n_emb = pipe_v.encode_prompt(prompt=str(payload["prompt"]), device=f"cuda:{vid_dev}")
                        b4096 = torch.from_numpy(spoke7_meta["vec"]).to(device=p_emb.device, dtype=p_emb.dtype).view(1, 1, 4096)
                        vid_kwargs["prompt_embeds"] = p_emb + 0.12 * b4096
                        if n_emb is not None:
                            vid_kwargs["negative_prompt_embeds"] = n_emb
                    except Exception:
                        vid_kwargs["prompt"] = str(payload["prompt"])
                else:
                    vid_kwargs["prompt"] = str(payload["prompt"])
                frames = pipe_v(**vid_kwargs).frames[0]
            with tempfile.TemporaryDirectory() as td:
                raw_mp4 = os.path.join(td, "raw.mp4")
                final_mp4 = os.path.join(td, "final.mp4")
                export_to_video(frames, raw_mp4, fps=fps)
                ff = shutil.which("ffmpeg")
                if not ff:
                    try:
                        import imageio_ffmpeg
                        ff = imageio_ffmpeg.get_ffmpeg_exe()
                    except Exception:
                        ff = None
                if ff:
                    subprocess.run(
                        [ff, "-y", "-i", raw_mp4, "-c:v", "libx264", "-profile:v", "baseline", "-level", "3.1", "-pix_fmt", "yuv420p", "-movflags", "+faststart", final_mp4],
                        check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                    )
                use_mp4 = final_mp4 if os.path.isfile(final_mp4) else raw_mp4
                mp4_bytes = open(use_mp4, "rb").read()
            return {
                "ok": True,
                "model_id": "Wan2.2-TI2V-5B-HG8-16R",
                "engine": "native-hg-imma64",
                "frames": len(frames),
                "with_audio": False,
                "mp4_base64": base64.b64encode(mp4_bytes).decode("ascii"),
                **({"spoke_used": "spoke7_l39_to_wan22"} if spoke7_meta else {}),
                "duration_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            }
        with CACHE.setdefault("_vid_lock", threading.Lock()):
            return _do_vid()

    if op == "generate_song":
        # Clover v4 Co-Resident Native HG Singing Specialist: `ACE-Step-1.5-HG` (377 HG8 + 196 HG4 Linears, ~1.24s per 12s song!)
        def _do_song():
            t0 = time.perf_counter()
            lyrics = str(payload.get("lyrics", ""))
            style = str(payload.get("style", "melodic vocals, clear pitch and vibrato, studio mix"))
            spoke6_meta = _project_l39_spoke("spoke6_l39_to_acestep", payload.get("l39_out_f16_b64"))
            if spoke6_meta is not None:
                style = f"{style}, expressive dynamic phrasing"
            dur_s = max(5.0, min(120.0, float(payload.get("duration_sec", 12.0))))
            for mp in ("/workspace/clover-ai-system/src/models/media", "/workspace/clover-framework/clover-ai-system/src/models/media", "/workspace/v4-staging/ACE-Step-1.5"):
                if os.path.isdir(mp) and mp not in sys.path:
                    sys.path.insert(0, mp)
            if "ace_step_hg" not in CACHE:
                from hg_media_pack_and_run import load_acestep15_hg_handlers
                dit_h, llm_h, _ = load_acestep15_hg_handlers(ace_hg_dir=os.path.join(MDIR, "ace-step-1.5-hg"), dev=0)
                CACHE["ace_step_hg"] = (dit_h, llm_h)
            dit_h, llm_h = CACHE["ace_step_hg"]
            from acestep.inference import GenerationConfig, GenerationParams, generate_music
            with tempfile.TemporaryDirectory() as td:
                params = GenerationParams(
                    task_type="text2music",
                    caption=style,
                    lyrics=lyrics,
                    duration=dur_s,
                    inference_steps=int(payload.get("steps", 8)),
                    seed=int(payload.get("seed", 42)),
                )
                cfg = GenerationConfig(batch_size=1, audio_format="wav")
                res = generate_music(dit_h, llm_h, params, cfg, save_dir=td)
                if not res.success or not res.audios:
                    raise RuntimeError("ACE-Step-1.5-HG generation returned empty audio")
                wav_bytes = open(res.audios[0]["path"], "rb").read()
            return {
                "ok": True,
                "model_id": "ACE-Step-1.5-HG8-16R",
                "engine": "native-hg-imma64",
                "mime": "audio/wav",
                "audio_base64": base64.b64encode(wav_bytes).decode("ascii"),
                **({"spoke_used": "spoke6_l39_to_acestep"} if spoke6_meta else {}),
                "duration_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            }
        with GPU_LOCK:
            return _do_song()

    raise ValueError(f"Unknown sense op: {op}")

class _H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        return
    def do_GET(self):
        if self.path == "/health":
            warm_keys = sorted(k for k in CACHE.keys() if not k.startswith("_"))
            body_h = json.dumps({"ok": True, "warm_specialists": warm_keys}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body_h)))
            self.end_headers()
            self.wfile.write(body_h)
            return
        self.send_response(404)
        self.end_headers()
    def do_POST(self):
        hdr_sk = self.headers.get("X-Clover-Sense-Key", "")
        if not hdr_sk:
            auth_h = self.headers.get("Authorization", "")
            if auth_h.startswith("Bearer "):
                hdr_sk = auth_h[7:].strip()
        if EXPECTED_KEY and not secrets.compare_digest(hdr_sk, EXPECTED_KEY):
            self.send_response(403)
            self.end_headers()
            return
        n = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(n).decode("utf-8"))
        want_stream = (
            self.path.startswith("/sense/stream")
            or bool(body.get("stream"))
            or ("application/x-ndjson" in self.headers.get("Accept", ""))
        )
        if want_stream:
            cancel_ev = threading.Event()
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("X-Accel-Buffering", "no")
            self.end_headers()
            try:
                for evt in _stream_op(body["op"], body.get("payload", {}), cancel_ev=cancel_ev):
                    line_b = (json.dumps(evt, ensure_ascii=False) + "\n").encode("utf-8")
                    self.wfile.write(line_b)
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                cancel_ev.set()
            except Exception as exc:
                cancel_ev.set()
                try:
                    err_b = (json.dumps({"event": "error", "ok": False, "error": str(exc)}) + "\n").encode("utf-8")
                    self.wfile.write(err_b)
                    self.wfile.flush()
                except Exception:
                    pass
            return
        try:
            res = _run_op(body["op"], body.get("payload", {}))
            raw = json.dumps(res).encode("utf-8")
            self.send_response(200)
        except Exception as exc:
            raw = json.dumps({"ok": False, "error": str(exc)}).encode("utf-8")
            self.send_response(500)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

def _prewarm_specialists():
    if os.environ.get("CLOVER_PREWARM_MEDIA", "1") == "0":
        return
    try:
        with GPU_LOCK:
            f2_dir = os.path.join(MDIR, "flux2-klein-4b-hg")
            media_so = next((p for p in (
                "/workspace/clover-ai-system/src/models/media/libhg_media_engine.so",
                "/workspace/clover-framework/clover-ai-system/src/models/media/libhg_media_engine.so",
                "/mnt/nvme1/clover-system-live/repo/clover-ai-system/src/models/media/libhg_media_engine.so",
            ) if os.path.isfile(p)), "")
            if os.path.isdir(f2_dir) and media_so and "hg_flux2" not in CACHE:
                import ctypes
                from tokenizers import Tokenizer
                accel_so = next((p for p in ("/workspace/hg-cache/bin/libhg_cuda_accel.so", "/mnt/nvme1/clover-system-live/hg-cache/bin/libhg_cuda_accel.so") if os.path.isfile(p)), "")
                if accel_so:
                    ctypes.CDLL(accel_so, mode=ctypes.RTLD_GLOBAL)
                lib = ctypes.CDLL(media_so)
                lib.hg_flux2_init.argtypes = [ctypes.c_char_p, ctypes.c_int]
                lib.hg_flux2_init.restype = ctypes.c_int
                lib.hg_flux2_generate_rgb_u8.argtypes = [
                    ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int,
                    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint64,
                    ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_uint8),
                    ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
                ]
                lib.hg_flux2_generate_rgb_u8.restype = ctypes.c_int
                if lib.hg_flux2_init(f2_dir.encode("utf-8"), 0) == 0:
                    tok = Tokenizer.from_file(os.path.join(f2_dir, "tokenizer", "tokenizer.json"))
                    CACHE["hg_flux2"] = (lib, tok)
                    print("[sense-daemon] Pre-warmed FLUX.2-klein-4B-HG8 on media GPU 0", flush=True)
            ace_dir = os.path.join(MDIR, "ace-step-1.5-hg")
            if os.path.isdir(ace_dir) and "ace_step_hg" not in CACHE:
                for mp in ("/workspace/clover-ai-system/src/models/media", "/workspace/clover-framework/clover-ai-system/src/models/media", "/workspace/v4-staging/ACE-Step-1.5"):
                    if os.path.isdir(mp) and mp not in sys.path:
                        sys.path.insert(0, mp)
                from hg_media_pack_and_run import load_acestep15_hg_handlers
                dit_h, llm_h, _ = load_acestep15_hg_handlers(ace_hg_dir=ace_dir, dev=0)
                CACHE["ace_step_hg"] = (dit_h, llm_h)
                print("[sense-daemon] Pre-warmed ACE-Step-1.5-HG on media GPU 0", flush=True)
            try:
                if "qwen4_vision_hg8" not in CACHE:
                    from system.qwen4_native_vision import Qwen4NativeVisionHG8Organ
                    CACHE["qwen4_vision_hg8"] = Qwen4NativeVisionHG8Organ(dev=0)
                    print("[sense-daemon] Pre-warmed Qwen4 Native 27-Layer Vision Encoder (vision_encoder.hg8, 83 HG8 TC linears) on cuda:0", flush=True)
            except Exception as exc_qv:
                print(f"[sense-daemon] Qwen4 Vision HG8 prewarm warning: {exc_qv}", flush=True)
            vlm_dir = os.path.join(MDIR, "qwen2.5-vl-3b")
            # Only pre-warm legacy 7.2 GiB Qwen2.5-VL-3B if native Qwen4 vision_encoder.hg8 is unavailable or explicitly requested
            if (
                ("qwen4_vision_hg8" not in CACHE or os.environ.get("CLOVER_PREWARM_LEGACY_VLM", "0") == "1")
                and (os.path.isdir(vlm_dir) or os.environ.get("CLOVER_AUTO_PULL_VLM", "1") == "1")
                and "vlm" not in CACHE
            ):
                import torch
                from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
                repo_id = vlm_dir if os.path.isdir(vlm_dir) else "Qwen/Qwen2.5-VL-3B-Instruct"
                vlm_proc = AutoProcessor.from_pretrained(repo_id, min_pixels=128 * 28 * 28, max_pixels=768 * 28 * 28)
                vlm_mod = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                    repo_id, torch_dtype=torch.bfloat16, device_map={"": 0}
                ).eval()
                CACHE["vlm"] = (vlm_mod, vlm_proc)
                print("[sense-daemon] Pre-warmed Qwen2.5-VL-3B-Instruct on media GPU 0", flush=True)
    except Exception as exc:
        print(f"[sense-daemon] GPU 0 media prewarm warning: {exc}", flush=True)

    try:
        wan_dir = os.path.join(MDIR, "wan22-ti2v-5b-hg")
        if os.path.isdir(wan_dir):
            with CACHE.setdefault("_vid_lock", threading.Lock()):
                import torch as _tw
                if "vid_pipe_hg" not in CACHE and (_tw.cuda.device_count() >= 2 or os.environ.get("CLOVER_PREWARM_VIDEO", "0") == "1"):
                    import torch
                    for mp in ("/workspace/clover-ai-system/src/models/media", "/workspace/clover-framework/clover-ai-system/src/models/media"):
                        if os.path.isdir(mp) and mp not in sys.path:
                            sys.path.insert(0, mp)
                    vid_dev = 1 if torch.cuda.device_count() >= 2 else 0
                    from hg_media_pack_and_run import load_wan22_hg_pipeline
                    CACHE["vid_pipe_hg"] = load_wan22_hg_pipeline(wan_dir, dev=vid_dev)
                    print(f"[sense-daemon] Pre-warmed Wan2.2-TI2V-5B-HG on media GPU {vid_dev}", flush=True)
    except Exception as exc:
        print(f"[sense-daemon] Video GPU prewarm warning: {exc}", flush=True)

    try:
        with GPU_LOCK:
            import torch
            aud_dev = "cuda:1" if (torch.cuda.is_available() and torch.cuda.device_count() >= 2) else ("cuda:0" if torch.cuda.is_available() else "cpu")
            omni_dev = "cuda:1" if (torch.cuda.is_available() and torch.cuda.device_count() >= 2) else ("cuda:0" if torch.cuda.is_available() else "cpu")
            k_dir = os.path.join(MDIR, "kokoro-82m")
            if os.path.isdir(k_dir) and "voice" not in CACHE:
                from system.live_converters import load_live_kokoro_voice_converter
                k_voice = load_live_kokoro_voice_converter(k_dir)
                try:
                    from system.multilingual_indic_voice import MultilingualIndicVoiceRouter
                    CACHE["voice"] = MultilingualIndicVoiceRouter(kokoro_voice=k_voice, enable_indic_parler=False, device=aud_dev)
                except Exception:
                    CACHE["voice"] = k_voice
            if "gpu_ear" not in CACHE:
                try:
                    from system.multilingual_indic_voice import GpuMultilingualIndicEar
                    CACHE["gpu_ear"] = GpuMultilingualIndicEar(device=aud_dev)
                except Exception:
                    CACHE["gpu_ear"] = None
            if "direct_sound" not in CACHE:
                try:
                    from system.direct_sound_organ import DirectSoundSenseOrgan
                    CACHE["direct_sound"] = DirectSoundSenseOrgan(
                        device=omni_dev,
                        omni_model_dir=os.path.join(MDIR, "qwen2.5-omni-thinker-hg4"),
                        use_hg4=False,
                        enable_talker=False,
                        naturelm_model_dir=os.path.join(MDIR, "naturelm-audio-hg4"),
                        naturelm_engine=CACHE.get("naturelm_hg4"),
                        ast_classifier=getattr(CACHE.get("gpu_ear"), "ast_pipe", None),
                        voice_organ=CACHE.get("voice"),
                    )
                except Exception:
                    CACHE["direct_sound"] = None
            try:
                v_w = CACHE.get("voice")
                if v_w is not None and hasattr(v_w, "synthesize_clauses"):
                    v_w.synthesize_clauses("Ready.")
            except Exception:
                pass
            print(f"[sense-daemon] Pre-warmed Direct Sound Organ ({omni_dev}) + Multilingual Voice ({aud_dev})", flush=True)
            try:
                from safetensors.torch import load_file
                from system.slow_steady_trainer import DeepOrganSpokeBridge, SEVEN_ORGAN_SPOKES
                spoke_dir = "/workspace/training_slow_steady"
                if os.path.isdir(spoke_dir) and "thalamic_spokes" not in CACHE:
                    spokes_loaded = {}
                    for sp in SEVEN_ORGAN_SPOKES:
                        sid = sp["id"]
                        port_sp = sp["port"]
                        d_in = int(sp["organ_dim"]) if port_sp == "L0_in" else int(sp["hub_dim"])
                        d_out = int(sp["hub_dim"]) if port_sp == "L0_in" else int(sp["organ_dim"])
                        ck = os.path.join(spoke_dir, f"{sid}__qwen4-35b-conscience-v1.safetensors")
                        if os.path.isfile(ck):
                            t_dev = ("cuda:0" if torch.cuda.is_available() else "cpu") if sid in ("spoke4_vl3b_to_l0", "spoke5_l39_to_flux2", "spoke7_l39_to_wan22") else aud_dev
                            net_sp = DeepOrganSpokeBridge(d_in=d_in, d_out=d_out, hidden_dim=2048).to(t_dev)
                            net_sp.load_state_dict(load_file(ck), strict=True)
                            net_sp.eval()
                            spokes_loaded[sid] = (net_sp, t_dev)
                    CACHE["thalamic_spokes"] = spokes_loaded
                    print(f"[sense-daemon] Mounted {len(spokes_loaded)}/7 Gate-L R^2048 Spokes", flush=True)
            except Exception as exc_sp:
                print(f"[sense-daemon] Spoke prewarm warning: {exc_sp}", flush=True)
            try:
                m_dir = os.path.join(MDIR, "meeting-ear-hg4")
                if os.path.isdir(m_dir) and "meeting_ear" not in CACHE:
                    from system.meeting_ear_organ import MeetingEarHG4Organ
                    sp1_ref = (CACHE.get("thalamic_spokes") or {}).get("spoke1_omni_ear_to_l0")
                    CACHE["meeting_ear"] = MeetingEarHG4Organ(
                        bundle_dir=m_dir,
                        device=aud_dev,
                        gallery_path=os.path.join(MDIR, "voiceprints.json"),
                        owner_name="Santhosh",
                        spoke1_bridge=sp1_ref,
                        lazy_gpu_load=False,
                    )
                    print(f"[sense-daemon] Pre-warmed HG4/HG8 Meeting-Grade Human Ear on {aud_dev}", flush=True)
            except Exception as exc_me:
                print(f"[sense-daemon] MeetingEar prewarm warning: {exc_me}", flush=True)
    except Exception as exc:
        print(f"[sense-daemon] Audio prewarm warning: {exc}", flush=True)

threading.Thread(target=_prewarm_specialists, daemon=True).start()
port = int(sys.argv[1])
ThreadingHTTPServer(("127.0.0.1", port), _H).serve_forever()
"""


_REMOTE_SENSE_WORKER_PY = r"""
import base64, io, json, os, sys

req = json.loads(sys.stdin.read())
op = req["op"]
payload = req["payload"]

for r_cand in (
    "/mnt/nvme1/clover-system-live/repo/clover-ai-system",
    "/workspace/clover-framework/clover-ai-system",
    "/opt/clover-k3/clover-framework/clover-ai-system",
):
    if os.path.isdir(r_cand) and r_cand not in sys.path:
        sys.path.insert(0, r_cand)

models_dirs = ["/mnt/nvme1/clover-system-live/models", "/workspace/models"]
mdir = next((d for d in models_dirs if os.path.isdir(d)), "/tmp/clover-models")

if op == "speak":
    from system.live_converters import load_live_kokoro_voice_converter
    from system.sense_hear_speak import write_wav_pcm16_0b
    voice = load_live_kokoro_voice_converter(os.path.join(mdir, "kokoro-82m"))
    out = voice.synthesize_clauses(str(payload["text"]))
    wav_bytes = write_wav_pcm16_0b(out["audio"], sample_rate=out["sample_rate"])
    print("CLOVER_SENSE_OUT:" + json.dumps({
        "ok": True,
        "converter_id": out["converter_id"],
        "clauses_spoken": out["clauses_spoken"],
        "sample_rate": out["sample_rate"],
        "duration_sec": round(out["audio_samples"] / max(1, out["sample_rate"]), 2),
        "wav_base64": base64.b64encode(wav_bytes).decode("ascii"),
    }))
elif op == "hear":
    from system.live_converters import load_live_sherpa_ear_converter
    from system.sense_hear_speak import read_wav_pcm_0b
    wav_raw = base64.b64decode(payload["wav_base64"])
    pcm, sr = read_wav_pcm_0b(wav_raw)
    pk_dir = os.path.join(mdir, "parakeet/sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8")
    ms_dir = os.path.join(mdir, "moonshine/sherpa-onnx-moonshine-base-en-int8")
    if os.path.isdir(pk_dir):
        ear = load_live_sherpa_ear_converter(pk_dir, arch="parakeet", license_spdx="CC-BY-4.0")
    else:
        ear = load_live_sherpa_ear_converter(ms_dir, arch="moonshine", license_spdx="MIT")
    res = ear.transcribe_with_telemetry(pcm, sr)
    print("CLOVER_SENSE_OUT:" + json.dumps({"ok": True, **res}))
elif op == "see_ocr":
    from system.live_converters import load_live_paddleocr_vl_converter, load_live_rapidocr_vision_converter
    raw_bytes = base64.b64decode(payload["file_base64"])
    pvl_dir = os.path.join(mdir, "paddleocr-vl-1.6")
    if os.path.isdir(pvl_dir):
        conv = load_live_paddleocr_vl_converter(pvl_dir)
    else:
        conv = load_live_rapidocr_vision_converter(os.path.join(mdir, "rapidocr-ppocrv4"))
    if "page_indices" in payload and isinstance(payload["page_indices"], list):
        pages_out = {str(int(i)): conv.ocr_page(raw_bytes, int(i)) for i in payload["page_indices"]}
        print("CLOVER_SENSE_OUT:" + json.dumps({"ok": True, "converter_id": conv.manifest.converter_id, "pages": pages_out}))
    else:
        page_idx = int(payload.get("page_index", 0))
        txt = conv.ocr_page(raw_bytes, page_idx)
        print("CLOVER_SENSE_OUT:" + json.dumps({"ok": True, "converter_id": conv.manifest.converter_id, "text": txt}))
else:
    raise ValueError(f"Unknown sense op: {op}")
"""


def _build_remote_attach_or_bootstrap_script(preferred_port: int, serve_model: str) -> str:
    """Python bootstrap script executed over `python3 -u -` on the remote SSH host.

    Streams real-time `CLOVER_PROGRESS_JSON:{...}` lines (`flush=True`), reuses any healthy
    existing Clover HG4 server, launches detached `start_new_session=True` processes with `0600`
    auth keys, and starts the persistent `clover_sense_daemon` HTTP worker.
    """
    sense_daemon_src = json.dumps(_REMOTE_SENSE_DAEMON_PY)
    return f"""import json, os, re, secrets, shutil, subprocess, sys, time, urllib.request

def emit_prog(pct, detail):
    print("CLOVER_PROGRESS_JSON:" + json.dumps({{"pct": pct, "detail": detail}}), flush=True)

def check_port(p, key=""):
    hdrs = {{"Authorization": f"Bearer {{key}}"}} if key else {{}}
    req = urllib.request.Request(f"http://127.0.0.1:{{p}}/v1/models", headers=hdrs)
    data = json.loads(urllib.request.urlopen(req, timeout=2.5).read())
    return [m["id"] for m in data.get("data", [])]

work = "/workspace" if os.path.isdir("/workspace") else ("/mnt/nvme1/clover-autohost" if os.path.isdir("/mnt/nvme1") else "/tmp/clover-host")
os.makedirs(work, exist_ok=True)
try:
    _free_gib = shutil.disk_usage(work).free / float(1024 ** 3)
    if _free_gib < 25.0:
        emit_prog(23, f"WARNING: Low free disk ({{_free_gib:.1f}} GiB < 25 GiB recommended in {{work}}); large model downloads may fail.")
except Exception:
    pass
secret_dir = "/root/.clover" if (hasattr(os, "geteuid") and os.geteuid() == 0 and os.path.isdir("/root")) else os.path.join(work, ".clover_secrets")
os.makedirs(secret_dir, mode=0o700, exist_ok=True)
try:
    os.chmod(secret_dir, 0o700)
except Exception:
    pass

def ensure_secret(fname, legacy_path=""):
    fpath = os.path.join(secret_dir, fname)
    if os.path.isfile(fpath):
        val = open(fpath, "r", encoding="utf-8").read().strip()
        if val:
            return val
    if legacy_path and os.path.isfile(legacy_path):
        val = open(legacy_path, "r", encoding="utf-8").read().strip()
        if val:
            fd = os.open(fpath, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            os.write(fd, val.encode("utf-8"))
            os.close(fd)
            return val
    val = secrets.token_hex(24)
    fd = os.open(fpath, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    os.write(fd, val.encode("utf-8"))
    os.close(fd)
    return val

def ensure_sense_daemon():
    sense_port = 8794
    s_key = ensure_secret("sense_key", os.path.join(work, ".clover_sense_key"))
    daemon_py = os.path.join(work, "clover_sense_daemon.py")
    expected_src = {sense_daemon_src}
    cur_src = ""
    if os.path.isfile(daemon_py):
        try:
            with open(daemon_py, "r", encoding="utf-8") as fh:
                cur_src = fh.read()
        except Exception:
            cur_src = ""
    daemon_updated = cur_src != expected_src
    if daemon_updated:
        with open(daemon_py, "w", encoding="utf-8") as fh:
            fh.write(expected_src)
        subprocess.run(["pkill", "-f", "clover_sense_daemon\\.py"], check=False)
        time.sleep(0.5)
    if not daemon_updated:
        try:
            if urllib.request.urlopen(f"http://127.0.0.1:{{sense_port}}/health", timeout=1.5).status == 200:
                return sense_port, s_key
        except Exception:
            pass
    py_cand = next((p for p in ("/mnt/nvme1/clover-system-live/venv/bin/python", "/venv/main/bin/python", os.path.join(work, "venv/bin/python")) if os.path.isfile(p)), "python3")
    repo_cand = next((p for p in (os.path.join(work, "clover-ai-system"), "/mnt/nvme1/clover-system-live/clover-ai-system") if os.path.isdir(p)), work)
    env = dict(os.environ, CLOVER_SENSE_KEY=s_key, PYTHONUNBUFFERED="1", PYTHONPATH=repo_cand)
    try:
        gpu_lines = subprocess.check_output(["nvidia-smi", "-L"], text=True, timeout=4).strip().splitlines()
        if len(gpu_lines) >= 4:
            env["CUDA_VISIBLE_DEVICES"] = "%d,%d" % (len(gpu_lines) - 2, len(gpu_lines) - 1)
        elif len(gpu_lines) >= 2:
            env["CUDA_VISIBLE_DEVICES"] = str(len(gpu_lines) - 1)
    except Exception:
        pass
    subprocess.Popen(
        [py_cand, "-u", daemon_py, str(sense_port)],
        stdin=subprocess.DEVNULL,
        stdout=open(os.path.join(work, "sense_daemon.log"), "a"),
        stderr=subprocess.STDOUT,
        start_new_session=True,
        close_fds=True,
        env=env,
    )
    for _ in range(15):
        try:
            if urllib.request.urlopen(f"http://127.0.0.1:{{sense_port}}/health", timeout=1.0).status == 200:
                return sense_port, s_key
        except Exception:
            time.sleep(0.25)
    return 0, ""

def ensure_host_studio_daemon(gw_port, gw_key, wk_ports, sp, sk, sel_model):
    d_tok = ensure_secret("daemon_token")
    h_tok = ensure_secret("human_token")
    repo_sys = next((r for r in ("/workspace/clover-framework/clover-ai-system", "/mnt/nvme1/clover-system-live/repo/clover-ai-system", os.path.join(work, "clover-framework/clover-ai-system")) if os.path.isdir(os.path.join(r, "system"))), "")
    if not repo_sys:
        return 0, d_tok, h_tok
    hdrs = {{"Authorization": f"Bearer {{d_tok}}"}}
    for cand_sp in (8795, 8796, 8080):
        try:
            req = urllib.request.Request(f"http://127.0.0.1:{{cand_sp}}/api/health", headers=hdrs)
            if urllib.request.urlopen(req, timeout=1.5).status == 200:
                return cand_sp, d_tok, h_tok
        except Exception:
            pass
    # Prefer 8795 first before 8080 (Vast.ai / RunPod occupy 8080 for Jupyter/portal!)
    import socket as _sock
    studio_port = 8795
    for cand_sp in (8795, 8796, 8080):
        s_test = _sock.socket(_sock.AF_INET, _sock.SOCK_STREAM)
        try:
            s_test.bind(("127.0.0.1", cand_sp))
            studio_port = cand_sp
            s_test.close()
            break
        except OSError:
            s_test.close()
    py_cand = next((p for p in ("/mnt/nvme1/clover-system-live/venv/bin/python", "/venv/main/bin/python", os.path.join(work, "venv/bin/python")) if os.path.isfile(p)), "python3")
    ws_root = os.path.join(work, "clover-workspaces")
    st_root = os.path.join(secret_dir, "studio_state")
    os.makedirs(ws_root, exist_ok=True)
    os.makedirs(st_root, mode=0o700, exist_ok=True)
    env = dict(
        os.environ,
        PYTHONPATH=repo_sys,
        PYTHONUNBUFFERED="1",
        CLOVER_HOST_NATIVE="1",
        CLOVER_DAEMON_SECRET_FILE=os.path.join(secret_dir, "daemon_token"),
        CLOVER_HUMAN_SECRET_FILE=os.path.join(secret_dir, "human_token"),
        CLOVER_GATEWAY_KEY_FILE=os.path.join(secret_dir, "gateway_key"),
        CLOVER_SENSE_KEY_FILE=os.path.join(secret_dir, "sense_key"),
        CLOVER_LOCAL_GATEWAY_PORT=str(gw_port),
        CLOVER_LOCAL_WORKER_PORTS=",".join(str(p) for p in wk_ports),
        CLOVER_LOCAL_SENSE_PORT=str(sp),
        CLOVER_SELECTED_MODEL=str(sel_model),
        CLOVER_WORKSPACE_ROOT=ws_root,
        CLOVER_STATE_ROOT=st_root,
    )
    if os.path.isdir("/root/.clover-memory-repo/.git") and os.path.isfile("/root/.clover_secrets/memory_git_askpass"):
        env.setdefault("CLOVER_MEMORY_REPO_DIR", "/root/.clover-memory-repo")
        env.setdefault("CLOVER_MEMORY_GIT_ASKPASS", "/root/.clover_secrets/memory_git_askpass")
    # Ensure 3-Speed Lifelong Curiosity & 23:30 IST Nightly REM Daemon is supervised automatically!
    rem_script = os.path.join(repo_sys, "system/lifelong_curiosity_and_rem_daemon.py")
    if os.path.isfile(rem_script):
        try:
            rem_running = subprocess.run(["pgrep", "-f", "lifelong_curiosity_and_rem_daemon\\.py"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False).returncode == 0
            if not rem_running:
                subprocess.Popen(
                    [
                        py_cand, "-u", rem_script,
                        "--memory-dir", "/dev/shm/clover-memory",
                        "--conversations-root", os.path.join(st_root, "conversations"),
                        "--training-dir", os.path.join(work, "training_slow_steady"),
                        "--git-repo-dir", "/root/.clover-memory-repo",
                        "--gateway-url", f"http://127.0.0.1:{{gw_port}}",
                        "--gateway-key-file", os.path.join(secret_dir, "gateway_key"),
                        "--studio-url", f"http://127.0.0.1:{{studio_port}}",
                        "--daemon-secret-file", os.path.join(secret_dir, "daemon_secret"),
                        "--rem-ist-hour", "23",
                        "--rem-ist-minute", "30",
                    ],
                    cwd=repo_sys,
                    stdin=subprocess.DEVNULL,
                    stdout=open(os.path.join(work, "lifelong_rem_daemon.log"), "a"),
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                    close_fds=True,
                    env=env,
                )
        except Exception:
            pass
    subprocess.Popen(
        [py_cand, "-u", "-m", "system", "--host", "127.0.0.1", "--port", str(studio_port), "--no-browser", "--host-native"],
        cwd=repo_sys,
        stdin=subprocess.DEVNULL,
        stdout=open(os.path.join(work, f"host_studio_{{studio_port}}.log"), "a"),
        stderr=subprocess.STDOUT,
        start_new_session=True,
        close_fds=True,
        env=env,
    )
    for _ in range(100):
        try:
            req = urllib.request.Request(f"http://127.0.0.1:{{studio_port}}/api/health", headers=hdrs)
            if urllib.request.urlopen(req, timeout=1.0).status == 200:
                return studio_port, d_tok, h_tok
        except Exception:
            time.sleep(0.25)
    return 0, d_tok, h_tok

emit_prog(25, "Scanning remote host for active Clover HG4 engine...")
try:
    my_uid = os.geteuid() if hasattr(os, "geteuid") else 0
    ps_out = subprocess.check_output(["pgrep", "-af", "gateway.py|clover_hg_serve.py|clover_lb"], text=True)
    gw_cands = []
    wk_cands = []
    keys = []
    kf = ensure_secret("gateway_key", os.path.join(work, ".clover_gateway_key"))
    if kf:
        keys.append(kf)
    keys.append("")
    for line in ps_out.splitlines():
        parts = line.split(None, 1)
        if not parts:
            continue
        pid_s = parts[0]
        try:
            if os.stat(f"/proc/{{pid_s}}").st_uid != my_uid:
                continue
        except Exception:
            continue
        m = re.search(r"--port\\s+(\\d+)", line)
        if not m:
            continue
        p_num = int(m.group(1))
        if ("gateway.py" in line or "clover_lb" in line) and p_num not in gw_cands:
            gw_cands.append(p_num)
        elif "clover_hg_serve.py" in line and p_num != 8796 and p_num not in wk_cands:
            wk_cands.append(p_num)
    wk_cands.sort()
    if 8790 in gw_cands:
        gw_cands = [8790, *[p for p in gw_cands if p != 8790]]
    trusted = [*gw_cands, *[p for p in wk_cands if p not in gw_cands]]
    for cand in trusted:
        for kcand in keys:
            try:
                models = check_port(cand, kcand)
                if models:
                    sel = "qwen4-35b-a3b" if "qwen4-35b-a3b" in models else ("clover-35b-a3b" if "clover-35b-a3b" in models else models[0])
                    live_workers = []
                    for wp in wk_cands:
                        try:
                            wp_models = check_port(wp, kcand)
                            if wp_models and sel in wp_models:
                                live_workers.append(wp)
                        except Exception:
                            pass
                    emit_prog(75, f"Attached to running HG4 engine on :{{cand}} (workers={{len(live_workers) or 1}}) - warming Senses & Host Studio...")
                    sp, sk = ensure_sense_daemon()
                    stp, dtok, htok = ensure_host_studio_daemon(cand, kcand, live_workers, sp, sk, sel)
                    print("CLOVER_READY_JSON:" + json.dumps({{"gateway_port": cand, "worker_ports": live_workers, "api_key": kcand, "models": models, "selected_brain": sel, "sense_port": sp, "sense_key": sk, "studio_port": stp, "daemon_token": dtok, "human_token": htok}}), flush=True)
                    raise SystemExit(0)
            except SystemExit:
                raise
            except Exception:
                pass
    # Unauthenticated fallback check ONLY without bearer key
    for fp in (8790, {preferred_port}, 8791, 8090, 8000):
        if fp in trusted:
            continue
        try:
            models = check_port(fp, "")
            if models:
                sp, sk = ensure_sense_daemon()
                sel = "clover-35b-a3b" if "clover-35b-a3b" in models else models[0]
                stp, dtok, htok = ensure_host_studio_daemon(fp, "", [], sp, sk, sel)
                print("CLOVER_READY_JSON:" + json.dumps({{"gateway_port": fp, "worker_ports": [], "api_key": "", "models": models, "selected_brain": sel, "sense_port": sp, "sense_key": sk, "studio_port": stp, "daemon_token": dtok, "human_token": htok}}), flush=True)
                raise SystemExit(0)
        except SystemExit:
            raise
        except Exception:
            pass
except SystemExit:
    raise
except Exception:
    pass

repo = os.path.join(work, "clover-framework")
if not os.path.isdir(repo):
    emit_prog(30, "Cloning Clover AI System repository (branch=main, depth=1)...")
    subprocess.check_call(["git", "clone", "--depth", "1", "--branch", "main", "https://github.com/santhoshsathish94/clover-framework.git", repo], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
elif os.path.isdir(os.path.join(repo, ".git")):
    emit_prog(30, "Syncing Clover AI System repository (origin/main)...")
    try:
        fr = subprocess.run(["git", "-C", repo, "fetch", "--depth", "1", "origin", "main"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=30, check=False)
        if fr.returncode == 0:
            subprocess.run(["git", "-C", repo, "checkout", "-f", "FETCH_HEAD"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=15, check=False)
    except Exception:
        pass

py_bin = "/venv/main/bin/python" if os.path.isfile("/venv/main/bin/python") else "python3"
if py_bin == "python3" and not os.path.isfile(os.path.join(work, "venv/bin/python")):
    emit_prog(36, "Creating isolated Python virtual environment...")
    subprocess.check_call(["python3", "-m", "venv", os.path.join(work, "venv")], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
if os.path.isfile(os.path.join(work, "venv/bin/python")):
    py_bin = os.path.join(work, "venv/bin/python")

emit_prog(40, "Verifying Python runtime packages (numpy, huggingface_hub, tokenizers, pytest, pypdf, Pillow)...")
subprocess.check_call([py_bin, "-m", "pip", "install", "-q", "numpy", "huggingface_hub", "tokenizers", "pytest", "pypdf", "Pillow"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

gw_key = ensure_secret("gateway_key", os.path.join(work, ".clover_gateway_key"))

log_file = os.path.join(work, "clover_autohost.log")
serve_script = os.path.join(repo, "clover-ai-system/src/tools/clover_hg_serve.py")
emit_prog(45, f"Booting detached HG4 engine ({{{serve_model!r}}} on 127.0.0.1:{preferred_port})...")
env = dict(os.environ, CLOVER_GATEWAY_API_KEY=gw_key, PYTHONUNBUFFERED="1")
srv_proc = subprocess.Popen(
    [py_bin, "-u", serve_script, "--model", {serve_model!r}, "--host", "127.0.0.1", "--port", "{preferred_port}"],
    stdin=subprocess.DEVNULL,
    stdout=open(log_file, "w"),
    stderr=subprocess.STDOUT,
    start_new_session=True,
    close_fds=True,
    env=env,
)
with open(os.path.join(work, "clover_serve.pid"), "w") as pf:
    pf.write(str(srv_proc.pid))

last_detail = ""
for tick in range(600):
    if srv_proc.poll() is not None:
        tail_txt = open(log_file, errors="replace").read()[-500:] if os.path.isfile(log_file) else "process exited"
        raise RuntimeError(f"clover_hg_serve exited early: {{tail_txt}}")
    for k_try in (gw_key, ""):
        try:
            models = check_port({preferred_port}, k_try)
            if models:
                emit_prog(78, "HG4 Brain online - starting persistent Senses & Host Studio...")
                sp, sk = ensure_sense_daemon()
                sel = "clover-35b-a3b" if "clover-35b-a3b" in models else models[0]
                stp, dtok, htok = ensure_host_studio_daemon({preferred_port}, k_try, [{preferred_port}], sp, sk, sel)
                print("CLOVER_READY_JSON:" + json.dumps({{"gateway_port": {preferred_port}, "worker_ports": [{preferred_port}], "api_key": k_try, "models": models, "selected_brain": sel, "sense_port": sp, "sense_key": sk, "studio_port": stp, "daemon_token": dtok, "human_token": htok}}), flush=True)
                raise SystemExit(0)
        except SystemExit:
            raise
        except Exception:
            pass
    if os.path.isfile(log_file):
        raw_tail = open(log_file, "rb").read()[-2048:].decode("utf-8", "ignore")
        parts = [p.strip() for p in re.split(r"[\\r\\n]+", raw_tail) if p.strip()]
        if parts:
            latest = parts[-1][:140]
            if latest != last_detail:
                last_detail = latest
                m_pct = re.search(r"(\\d+)%", latest)
                est_pct = 45 + int(int(m_pct.group(1)) * 0.30) if m_pct else min(75, 46 + tick // 8)
                emit_prog(est_pct, latest)
    time.sleep(1.0)
raise RuntimeError("Timed out starting remote Clover HG4 server; inspect " + log_file)
"""

