"""Unified `tsock://` Token Socket Bridge (`src/tools/clover_token_socket.py`).

Exposes both:
  1. The zero-Python `cloverd` `CLTS` v1 binary client (`CloverdClient`, `CloverdTelemetry`,
     `CloverdBodyTelemetry`, `CloverdPong`, `connect_cloverd`) from `src/cloverd/cloverd_client.py`.
  2. The `hg4-fusion-gateway` `TokenSocketServer`, `TokenSocketPool`, `StepHardwareMeter`, and
     `TSOCK_POOL` helpers so callers importing `clover_token_socket` from `src/tools/` resolve both cleanly.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

_THIS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _THIS_DIR.parents[1]

if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.cloverd.cloverd_client import (  # noqa: E402
    CLOVERD_DEFAULT_HTTP_PORT,
    CLOVERD_DEFAULT_TSOCK_PORT,
    CLOVERD_MAGIC,
    CLOVERD_PINNED_RING_BYTES,
    CLOVERD_PROTO_VERSION,
    OP_BODY_TELEMETRY,
    OP_EMBED_SOFT,
    OP_PING as CLOVERD_OP_PING,
    OP_PREFILL_GEN,
    OP_STOP,
    CloverdBodyTelemetry,
    CloverdClient,
    CloverdError,
    CloverdPong,
    CloverdTelemetry,
    CloverdTokenStream,
    parse_tsock_Endpoint,
)

# Re-export `hg4-fusion-gateway/clover_token_socket.py` symbols for `specialist_hg_server.py` compatibility
_GW_TSOCK_PATH = _THIS_DIR / "hg4-fusion-gateway" / "clover_token_socket.py"
_spec = importlib.util.spec_from_file_location("_clover_gw_token_socket", _GW_TSOCK_PATH)
assert _spec is not None and _spec.loader is not None
_gw_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_gw_mod)

TSOCK_MAGIC = _gw_mod.TSOCK_MAGIC
StepHardwareMeter = _gw_mod.StepHardwareMeter
TokenSocketServer = _gw_mod.TokenSocketServer
TokenSocketPool = _gw_mod.TokenSocketPool
TSOCK_POOL = getattr(_gw_mod, "TSOCK_POOL", None) or TokenSocketPool()
query_gpu_vram_snapshot = _gw_mod.query_gpu_vram_snapshot


def connect_cloverd(
    endpoint: str | tuple[str, int] = ("127.0.0.1", CLOVERD_DEFAULT_TSOCK_PORT),
    http_port: int = CLOVERD_DEFAULT_HTTP_PORT,
    timeout_s: float = 30.0,
) -> CloverdClient:
    """Create a persistent `TCP_NODELAY` `CLTS` v1 client connected to `cloverd`."""
    return CloverdClient(endpoint=endpoint, http_port=http_port, timeout_s=timeout_s)


__all__ = [
    "CLOVERD_DEFAULT_HTTP_PORT",
    "CLOVERD_DEFAULT_TSOCK_PORT",
    "CLOVERD_MAGIC",
    "CLOVERD_OP_PING",
    "CLOVERD_PINNED_RING_BYTES",
    "CLOVERD_PROTO_VERSION",
    "OP_BODY_TELEMETRY",
    "OP_EMBED_SOFT",
    "OP_PREFILL_GEN",
    "OP_STOP",
    "StepHardwareMeter",
    "TSOCK_MAGIC",
    "TSOCK_POOL",
    "TokenSocketPool",
    "TokenSocketServer",
    "CloverdBodyTelemetry",
    "CloverdClient",
    "CloverdError",
    "CloverdPong",
    "CloverdTelemetry",
    "CloverdTokenStream",
    "connect_cloverd",
    "parse_tsock_Endpoint",
    "query_gpu_vram_snapshot",
]
