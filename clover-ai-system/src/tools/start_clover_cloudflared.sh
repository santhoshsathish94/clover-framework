#!/usr/bin/env bash
# Zero-Cost Direct Cloudflare Tunnel Supervisor (`start_clover_cloudflared.sh`)
# Connects `https://api.cloverframework.com/` directly to the active GPU server's local `:8795` Studio
# using `--protocol http2` (avoiding container `rmem_max` 208 KiB QUIC UDP throttling on large HTML/SSE responses).
set -euo pipefail

CF_BIN="${CLOVER_CLOUDFLARED_BIN:-$(command -v cloudflared || echo /opt/instance-tools/bin/cloudflared)}"
if [ ! -x "$CF_BIN" ]; then
  curl -fsSL https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 -o /usr/local/bin/cloudflared
  chmod +x /usr/local/bin/cloudflared
  CF_BIN="/usr/local/bin/cloudflared"
fi

CF_DIR="${CLOVER_CLOUDFLARED_DIR:-/root/.cloudflared}"
CFG_FILE="${CF_DIR}/config.yml"
if [ ! -f "$CFG_FILE" ]; then
  echo "[clover-cloudflared] Missing ${CFG_FILE}; copy cert.pem, <tunnel_id>.json, and config.yml into ${CF_DIR} first." >&2
  exit 1
fi

TUN_ID="$(awk '/^tunnel:/ {print $2; exit}' "$CFG_FILE")"
pkill -f "cloudflared.*tunnel run" || true
sleep 1
nohup "$CF_BIN" --protocol http2 --config "$CFG_FILE" tunnel run "$TUN_ID" > /workspace/cloudflared_8795.log 2>&1 < /dev/null &
echo "[clover-cloudflared] Started direct HTTP/2 tunnel ${TUN_ID} -> http://127.0.0.1:8795 (log: /workspace/cloudflared_8795.log)"
