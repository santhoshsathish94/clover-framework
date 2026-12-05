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
import json
import os
from pathlib import Path
import queue
import re
import shlex
import socket
import subprocess
import sys
import threading
import time
from typing import Any, Callable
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
                    "Qwen3.6-35B-A3B-HG4 Coordinator Brain at 110–155 tok/s (35× faster than CPU)",
                    "Qwen3.5-27B-HG4 Native Vision (13.4 GiB) + PaddleOCR-VL-1.6 (0.9B) scanned PDF/table OCR",
                    "Parakeet-TDT-0.6B-v3 instant voice input (34× RTF) + Kokoro-82M natural speech output",
                    "Model2Vec 5-language router (91.7% Top-1 across 150 tools) + 100% of 0B exact proofs",
                ],
                "duplex_upgrade_note": "Add a 2nd 24 GB GPU (2× 4090 / 48 GB) if you want zero stream contention while streaming live camera + voice during long 35B generations.",
            },
            "parallelism_scale_out": {
                "badge": "⚡ Multi-GPU Parallelism & Scale-Out",
                "title": "4× to 8×+ GPUs (4×/8× RTX 4090, A100, H100, H200, B200, MI300X)",
                "summary": "Only needed when running parallel sub-agents, team-wide concurrent streams, or 120B–2.8T frontier escalation.",
                "what_you_get": [
                    "Dedicated parallel GPUs so Vision, Prover (Goedel-32B), Audio, and Brain run simultaneously with zero queueing",
                    "32–256+ clubbed concurrent streams (1,226–10,288 tok/s aggregate throughput)",
                    "4-GPU Nemotron-120B-HG4 (68.5 tok/s) or 8-GPU Kimi-K3.1-Pro 2.8T deep escalation",
                ],
                "honest_note": "Not needed for solo single-stream chat — 1× or 2× 24 GB already delivers full single-user token speed at 4×–8× lower hourly cost.",
            },
            "minimal_local_setup": {
                "badge": "💻📱 Minimal Local Setup (Laptop & Phone)",
                "title": "Laptop (16 GB RAM CPU or 8–12 GB GPU) & Phone Browser",
                "summary": "Zero cloud cost for exact 0B tools, digital documents, and lightweight use — with clear limits vs. a 24 GB GPU host.",
                "what_you_get": [
                    "Instant (<15 ms) 0B Exact BigInt Math, Rational Linear Solver, CSP Scheduler, Conformal Forecaster & Python AST",
                    "0B born-digital PDF & HTML extraction + local 0B 16×16 camera tile-diff + /direct slash tools",
                    "Compact LFM3-Omni-2B-HG4 / Qwen3.5-9B-HG4 on 8–12 GB laptop GPUs; 0 GB phone RAM when using phone browser as client",
                ],
                "what_you_miss": [
                    "No 35B / 27B high-speed reasoning (35B on CPU is ~3.5 tok/s vs 110–155 tok/s on 1× 4090; phones cannot host 35B weights offline)",
                    "No PaddleOCR-VL-1.6 GPU table/handwriting OCR on scanned PDFs & camera photos",
                    "No 34× RTF instant Parakeet voice transcription or Kokoro-82M neural voice synthesis without a host",
                    "No 128K long-context KV cache or parallel sub-agent execution",
                ],
            },
        },
        "minimum_floor": {
            "cpu_only": "8+ CPU cores, 16+ GB RAM, 25+ GB free disk (runs LFM3-Omni-2B-HG4 + Kokoro-82M + Moonshine + PP-OCRv4 + all 0B tools)",
            "entry_gpu": "1x 8–12 GB GPU (NVIDIA CUDA or AMD ROCm), 16+ GB RAM, 35+ GB disk (runs Qwen3-8B-HG4 / LFM3-2B-HG4 + full 5-sense converters)",
        },
        "scaling_tiers": [
            {
                "hardware": "1x 16–24 GB GPU (RTX 3090 / 4080 / 4090 / L4 / A10G)",
                "what_runs": "Qwen3.5-27B-HG4 (13.4 GiB native vision) or Qwen3.6-35B-A3B-HG4 + PaddleOCR-VL-1.6 + Parakeet-0.6B + Kokoro-82M",
                "benefit": "75–155 tok/s single-GPU 5-sense workstation (~$0.25–$0.40/hr)",
            },
            {
                "hardware": "2x 24 GB GPUs or 1x 48 GB GPU (2x 4090 / 2x 3090 / L40S / A6000)",
                "what_runs": "GPU 0: Uninterrupted 35B-HG4 Brain (128K KV) | GPU 1: 27B Vision + PaddleOCR-VL-1.6 + Duplex Parakeet/Kokoro",
                "benefit": "Zero stream contention: live vision & voice never pause Brain tokens",
            },
            {
                "hardware": "4x 24 GB GPUs or 1x 80+ GB GPU (4x 4090 / A100 / H100 / MI300X)",
                "what_runs": "Dedicated GPUs for 35B Brain + 27B Vision/OCR + Goedel-32B Prover + Duplex Audio — OR 4-GPU Nemotron-120B-HG4 (68.5 tok/s)",
                "benefit": "All specialist petals hot in VRAM simultaneously with instant 120B escalation",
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

    if hw.disk_free_gib < 20.0:
        warnings.append(
            f"Low free disk ({hw.disk_free_gib:.1f} GiB < 20 GiB recommended); large model downloads may fail."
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


class SSHHostManager:
    """Thread-safe manager for SSH host probing, streaming Clover provisioning, and dual `127.0.0.1` tunneling."""

    def __init__(self, *, ssh_dir: Path | None = None) -> None:
        self._ssh_dir = ssh_dir or (Path.home() / ".ssh")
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

    @property
    def generation(self) -> int:
        with self._lock:
            return self._generation

    def close(self) -> None:
        with self._lock:
            self._stop_tunnel_locked()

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

def _run_op(op, payload):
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
                CACHE["voice"] = load_live_kokoro_voice_converter(os.path.join(MDIR, "kokoro-82m"))
            out = CACHE["voice"].synthesize_clauses(route["lyrics_or_text"] or raw_text)
            wav_bytes = write_wav_pcm16_0b(out["audio"], sample_rate=out["sample_rate"])
            return {
                "ok": True,
                "converter_id": out["converter_id"],
                "clauses_spoken": out["clauses_spoken"],
                "sample_rate": out["sample_rate"],
                "duration_sec": round(out["audio_samples"] / max(1, out["sample_rate"]), 2),
                "wav_base64": base64.b64encode(wav_bytes).decode("ascii"),
            }

    if op == "hear":
        with GPU_LOCK:
            if "ear" not in CACHE:
                from system.live_converters import load_live_sherpa_ear_converter
                pk_dir = os.path.join(MDIR, "parakeet/sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8")
                ms_dir = os.path.join(MDIR, "moonshine/sherpa-onnx-moonshine-base-en-int8")
                if os.path.isdir(pk_dir):
                    CACHE["ear"] = load_live_sherpa_ear_converter(pk_dir, arch="parakeet", license_spdx="CC-BY-4.0")
                else:
                    CACHE["ear"] = load_live_sherpa_ear_converter(ms_dir, arch="moonshine", license_spdx="MIT")
            from system.sense_hear_speak import read_wav_pcm_0b
            wav_raw = base64.b64decode(payload["wav_base64"])
            pcm, sr = read_wav_pcm_0b(wav_raw)
            res = CACHE["ear"].transcribe_with_telemetry(pcm, sr)
            return {"ok": True, **res}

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
                vlm_proc = AutoProcessor.from_pretrained(repo_id, min_pixels=128 * 28 * 28, max_pixels=768 * 28 * 28)
                vlm_mod = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                    repo_id,
                    torch_dtype=torch.bfloat16,
                    device_map={"": 0},
                ).eval()
                CACHE["vlm"] = (vlm_mod, vlm_proc)
            vlm_mod, vlm_proc = CACHE["vlm"]
            prompt = str(payload.get("prompt") or "Describe clearly and accurately what is visible in this live frame (people, objects, UI windows, readable text, and layout).")
            max_new = max(32, min(256, int(payload.get("max_tokens", 140) or 140)))
            raw_img = base64.b64decode(str(payload["image_base64"]).strip())
            pil_im = Image.open(io.BytesIO(raw_img)).convert("RGB")
            if max(pil_im.size) > 1024:
                scale = 1024.0 / float(max(pil_im.size))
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
            return {
                "ok": True,
                "converter_id": "qwen2.5-vl-3b-instruct",
                "model_id": "Qwen/Qwen2.5-VL-3B-Instruct",
                "description": str(ans),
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
            with torch.inference_mode():
                frames = CACHE["vid_pipe_hg"](
                    prompt=str(payload["prompt"]),
                    height=int(payload.get("height", 480)),
                    width=int(payload.get("width", 832)),
                    num_frames=n_frames,
                    num_inference_steps=int(os.environ.get("CLOVER_VIDEO_STEPS", "12")),
                    guidance_scale=5.0,
                ).frames[0]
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
        if EXPECTED_KEY and not secrets.compare_digest(self.headers.get("X-Clover-Sense-Key", ""), EXPECTED_KEY):
            self.send_response(403)
            self.end_headers()
            return
        n = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(n).decode("utf-8"))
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
            vlm_dir = os.path.join(MDIR, "qwen2.5-vl-3b")
            if (os.path.isdir(vlm_dir) or os.environ.get("CLOVER_AUTO_PULL_VLM", "1") == "1") and "vlm" not in CACHE:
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
                if "vid_pipe_hg" not in CACHE:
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
            k_dir = os.path.join(MDIR, "kokoro-82m")
            if os.path.isdir(k_dir) and "voice" not in CACHE:
                from system.live_converters import load_live_kokoro_voice_converter
                CACHE["voice"] = load_live_kokoro_voice_converter(k_dir)
            ms_dir = os.path.join(MDIR, "moonshine/sherpa-onnx-moonshine-base-en-int8")
            pk_dir = os.path.join(MDIR, "parakeet/sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8")
            if "ear" not in CACHE:
                from system.live_converters import load_live_sherpa_ear_converter
                if os.path.isdir(pk_dir):
                    CACHE["ear"] = load_live_sherpa_ear_converter(pk_dir, arch="parakeet", license_spdx="CC-BY-4.0")
                elif os.path.isdir(ms_dir):
                    CACHE["ear"] = load_live_sherpa_ear_converter(ms_dir, arch="moonshine", license_spdx="MIT")
            print("[sense-daemon] Pre-warmed CPU Kokoro-82M + Speech-Ear (0B VRAM)", flush=True)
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
    try:
        if urllib.request.urlopen(f"http://127.0.0.1:{{sense_port}}/health", timeout=1.5).status == 200:
            return sense_port, s_key
    except Exception:
        pass
    daemon_py = os.path.join(work, "clover_sense_daemon.py")
    if not os.path.isfile(daemon_py):
        with open(daemon_py, "w", encoding="utf-8") as fh:
            fh.write({sense_daemon_src})
    py_cand = next((p for p in ("/mnt/nvme1/clover-system-live/venv/bin/python", "/venv/main/bin/python", os.path.join(work, "venv/bin/python")) if os.path.isfile(p)), "python3")
    env = dict(os.environ, CLOVER_SENSE_KEY=s_key, PYTHONUNBUFFERED="1")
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
    for cand_sp in (8795, 8080):
        try:
            req = urllib.request.Request(f"http://127.0.0.1:{{cand_sp}}/api/health", headers=hdrs)
            if urllib.request.urlopen(req, timeout=1.5).status == 200:
                return cand_sp, d_tok, h_tok
        except Exception:
            pass
    # Pick 8795 when 8080 is occupied by Vast.ai / RunPod Jupyter Notebook
    import socket as _sock
    studio_port = 8795
    for cand_sp in (8080, 8795, 8796):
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
    if os.path.isdir("/root/.clover-memory-repo/.git"):
        env.setdefault("CLOVER_MEMORY_REPO_DIR", "/root/.clover-memory-repo")
    if os.path.isfile("/root/.clover_secrets/memory_git_askpass"):
        env.setdefault("CLOVER_MEMORY_GIT_ASKPASS", "/root/.clover_secrets/memory_git_askpass")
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
    for _ in range(20):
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
    ps_out = subprocess.check_output(["pgrep", "-af", "gateway.py|clover_hg_serve.py"], text=True)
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
    emit_prog(30, "Cloning Clover AI System repository (depth=1)...")
    subprocess.check_call(["git", "clone", "--depth", "1", "--branch", "feat/clover-ai-system", "https://github.com/santhoshsathish94/clover-framework.git", repo], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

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

