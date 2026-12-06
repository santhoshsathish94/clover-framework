#!/usr/bin/env bash
# Clover AI System — 1-Command Self-Hosted GPU Bootstrap (`scripts/start_host.sh`)
# Usage:
#   git clone https://github.com/santhoshsathish94/clover-framework.git && bash clover-framework/clover-ai-system/scripts/start_host.sh
#   bash clover-framework/clover-ai-system/scripts/start_host.sh --tunnel=cloudflared
set -euo pipefail

TUNNEL_MODE="${CLOVER_SELFHOST_TUNNEL:-}"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --tunnel=*)
      TUNNEL_MODE="${1#*=}"
      shift
      ;;
    --tunnel)
      TUNNEL_MODE="${2:-}"
      shift 2
      ;;
    *)
      shift
      ;;
  esac
done
if [[ "${TUNNEL_MODE}" == "cloudflared" ]]; then
  export CLOVER_SELFHOST_TUNNEL="cloudflared"
  export CLOVER_GROUP_MODE="1"
fi

REPO_URL="${CLOVER_REPO_URL:-https://github.com/santhoshsathish94/clover-framework.git}"
BRANCH="${CLOVER_BRANCH:-main}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CANDIDATE_SYS_DIR="$(cd "${SCRIPT_DIR}/.." 2>/dev/null && pwd || true)"

if [[ -d "/workspace" && -w "/workspace" ]]; then
  WORK_DIR="${CLOVER_WORK_DIR:-/workspace}"
elif [[ -d "/mnt/nvme1" && -w "/mnt/nvme1" ]]; then
  WORK_DIR="${CLOVER_WORK_DIR:-/mnt/nvme1/clover-autohost}"
else
  WORK_DIR="${CLOVER_WORK_DIR:-$HOME/.clover-host}"
fi
mkdir -p "${WORK_DIR}"

# Disk space preflight (>= 25 GiB recommended for HG4 weights)
FREE_GIB="$(python3 -c 'import shutil, sys; print(int(shutil.disk_usage(sys.argv[1]).free // (1024**3)))' "${WORK_DIR}" 2>/dev/null || echo 100)"
if [[ "${FREE_GIB}" -lt 25 ]]; then
  echo "[clover] WARNING: Only ${FREE_GIB} GiB free disk in ${WORK_DIR} (>= 25 GiB recommended for HG4 models)." >&2
fi

# Locate or clone/update `main` branch of `clover-framework`
if [[ -f "${CANDIDATE_SYS_DIR}/system/web_studio_server.py" ]]; then
  REPO_ROOT="$(cd "${CANDIDATE_SYS_DIR}/.." && pwd)"
  if [[ -d "${REPO_ROOT}/.git" ]]; then
    echo "[clover] Updating existing repository at ${REPO_ROOT} (origin/${BRANCH})..."
    git -C "${REPO_ROOT}" fetch --depth 1 origin "${BRANCH}" >/dev/null 2>&1 || true
  fi
else
  REPO_ROOT="${WORK_DIR}/clover-framework"
  if [[ ! -d "${REPO_ROOT}/.git" ]]; then
    echo "[clover] Cloning ${REPO_URL} (branch=${BRANCH}) into ${REPO_ROOT}..."
    git clone --depth 1 --branch "${BRANCH}" "${REPO_URL}" "${REPO_ROOT}"
  else
    echo "[clover] Fetching latest ${BRANCH} in ${REPO_ROOT}..."
    git -C "${REPO_ROOT}" fetch --depth 1 origin "${BRANCH}" >/dev/null 2>&1 || true
    git -C "${REPO_ROOT}" checkout -f FETCH_HEAD >/dev/null 2>&1 || true
  fi
fi

CLOVER_SYS_DIR="${REPO_ROOT}/clover-ai-system"

# Select or create Python environment
if [[ -x "/mnt/nvme1/clover-system-live/venv/bin/python" ]]; then
  PY_BIN="/mnt/nvme1/clover-system-live/venv/bin/python"
elif [[ -x "/venv/main/bin/python" ]]; then
  PY_BIN="/venv/main/bin/python"
else
  if [[ ! -x "${WORK_DIR}/venv/bin/python" ]]; then
    echo "[clover] Creating isolated Python virtual environment in ${WORK_DIR}/venv..."
    python3 -m venv "${WORK_DIR}/venv"
  fi
  PY_BIN="${WORK_DIR}/venv/bin/python"
fi

echo "[clover] Verifying core Python dependencies..."
"${PY_BIN}" -m pip install -q numpy huggingface_hub tokenizers pytest pypdf Pillow

# Bootstrap HG4 Brain (:8791/:8790), Sense Daemon (:8794), and Host-Native Clover Studio (:8795 or :8080)
echo "[clover] Starting HG4 Brain, Direct Sound + Vision Senses, and Clover Studio..."
READY_LINE="$("${PY_BIN}" - "${CLOVER_SYS_DIR}" <<'PY'
import json, subprocess, sys

sys_dir = sys.argv[1]
if sys_dir not in sys.path:
    sys.path.insert(0, sys_dir)

from system.host_provisioner import _build_remote_attach_or_bootstrap_script

max_vram_mib = 0
try:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
        text=True,
        timeout=5,
    )
    vals = [int(x.strip()) for x in out.splitlines() if x.strip().isdigit()]
    if vals:
        max_vram_mib = max(vals)
except Exception:
    max_vram_mib = 0

serve_model = "qwen4-35b-a3b" if max_vram_mib >= 20000 else "lfm3-omni-2b"
script_src = _build_remote_attach_or_bootstrap_script(8791, serve_model)
proc = subprocess.Popen(
    [sys.executable, "-u", "-c", script_src],
    stdout=subprocess.PIPE,
    stderr=subprocess.STDOUT,
    text=True,
)
ready_json = ""
assert proc.stdout is not None
for raw in proc.stdout:
    ln = raw.strip()
    if ln.startswith("CLOVER_PROGRESS_JSON:"):
        p = json.loads(ln.split(":", 1)[1])
        print(f"  [{p.get('pct', 0):3d}%] {p.get('detail', '')}", file=sys.stderr, flush=True)
    elif ln.startswith("CLOVER_READY_JSON:"):
        ready_json = ln.split(":", 1)[1]
proc.wait()
if not ready_json:
    raise SystemExit("Failed to start Clover Studio host services.")
print(ready_json)
PY
)"

STUDIO_PORT="$("${PY_BIN}" -c 'import json, sys; print(json.loads(sys.argv[1]).get("studio_port") or 8795)' "${READY_LINE}")"
BRAIN_MODEL="$("${PY_BIN}" -c 'import json, sys; print(json.loads(sys.argv[1]).get("selected_brain") or "qwen4-35b-a3b")' "${READY_LINE}")"
DAEMON_TOKEN="$("${PY_BIN}" -c 'import json, sys; print(json.loads(sys.argv[1]).get("daemon_token") or "")' "${READY_LINE}")"

SSH_USER="$(whoami)"
HOST_IP="${PUBLIC_IPADDR:-${RUNPOD_PUBLIC_IP:-}}"
if [[ -z "${HOST_IP}" ]]; then
  HOST_IP="$(hostname -I 2>/dev/null | awk '{print $1}' || echo '<YOUR_GPU_IP>')"
fi
SSH_PORT="${VAST_TCP_PORT_22:-${RUNPOD_TCP_PORT_22:-22}}"

TUNNEL_INVITE_URL=""
TUNNEL_JOIN_CODE=""
if [[ "${TUNNEL_MODE}" == "cloudflared" ]]; then
  if command -v cloudflared >/dev/null 2>&1; then
    CLOUDFLARED_BIN="$(command -v cloudflared)"
  else
    mkdir -p "${WORK_DIR}/bin"
    CLOUDFLARED_BIN="${WORK_DIR}/bin/cloudflared"
    if [[ ! -x "${CLOUDFLARED_BIN}" ]]; then
      ARCH_RAW="$(uname -m)"
      case "${ARCH_RAW}" in
        aarch64|arm64) CF_ARCH="arm64" ;;
        *) CF_ARCH="amd64" ;;
      esac
      CF_DL_URL="https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-${CF_ARCH}"
      echo "[clover] Downloading official cloudflared (${CF_ARCH}) into ${CLOUDFLARED_BIN}..."
      curl -fsSL "${CF_DL_URL}" -o "${CLOUDFLARED_BIN}"
      chmod 755 "${CLOUDFLARED_BIN}"
    fi
  fi

  CF_PID_FILE="${WORK_DIR}/cloudflared_${STUDIO_PORT}.pid"
  CF_LOG_FILE="${WORK_DIR}/cloudflared_${STUDIO_PORT}.log"
  if [[ -f "${CF_PID_FILE}" ]]; then
    OLD_CF_PID="$(cat "${CF_PID_FILE}" 2>/dev/null || true)"
    if [[ -n "${OLD_CF_PID}" ]] && kill -0 "${OLD_CF_PID}" 2>/dev/null; then
      kill "${OLD_CF_PID}" 2>/dev/null || true
    fi
  fi
  : > "${CF_LOG_FILE}"
  echo "[clover] Starting cloudflared HTTPS tunnel -> http://127.0.0.1:${STUDIO_PORT}..."
  nohup "${CLOUDFLARED_BIN}" tunnel --no-autoupdate --url "http://127.0.0.1:${STUDIO_PORT}" > "${CF_LOG_FILE}" 2>&1 &
  echo $! > "${CF_PID_FILE}"

  TUNNEL_BASE_URL=""
  for _ in $(seq 1 50); do
    TUNNEL_BASE_URL="$(grep -Eo 'https://[a-zA-Z0-9-]+\.trycloudflare\.com' "${CF_LOG_FILE}" 2>/dev/null | head -n 1 || true)"
    if [[ -n "${TUNNEL_BASE_URL}" ]]; then
      break
    fi
    sleep 0.5
  done

  if [[ -n "${TUNNEL_BASE_URL}" ]]; then
    SEED_JSON="$("${PY_BIN}" - "${STUDIO_PORT}" "${DAEMON_TOKEN}" "${TUNNEL_BASE_URL}" <<'PY'
import json, sys, urllib.request

port, dtok, base_url = sys.argv[1], sys.argv[2], sys.argv[3]
req = urllib.request.Request(
    f"http://127.0.0.1:{port}/api/groups/seed-primary",
    data=json.dumps({"base_url": base_url, "enable_tunnel": True}).encode("utf-8"),
    headers={
        "Content-Type": "application/json",
        "Authorization": f"Bearer {dtok}",
    },
    method="POST",
)
with urllib.request.urlopen(req, timeout=5.0) as resp:
    print(resp.read().decode("utf-8"))
PY
)"
    TUNNEL_INVITE_URL="$("${PY_BIN}" -c 'import json, sys; print(json.loads(sys.argv[1]).get("invite_url") or "")' "${SEED_JSON}")"
    TUNNEL_JOIN_CODE="$("${PY_BIN}" -c 'import json, sys; print(json.loads(sys.argv[1]).get("join_code") or "")' "${SEED_JSON}")"
  else
    echo "[clover] WARNING: Timed out waiting for trycloudflare.com URL (see ${CF_LOG_FILE})." >&2
  fi
fi

echo ""
echo "========================================================================"
echo "  Clover AI System is LIVE on 127.0.0.1:${STUDIO_PORT} (${BRAIN_MODEL})"
echo "========================================================================"
if [[ -n "${TUNNEL_INVITE_URL}" ]]; then
  echo "  Phone / Friend HTTPS Group Invite Link (Mic + Camera Ready):"
  echo "     ${TUNNEL_INVITE_URL}"
  if [[ -n "${TUNNEL_JOIN_CODE}" ]]; then
    echo "     Group Join Code: ${TUNNEL_JOIN_CODE}"
  fi
  echo ""
fi
echo "  1) On your laptop/desktop terminal, open an SSH local port forward:"
if [[ "${SSH_PORT}" != "22" ]]; then
  echo "     ssh -N -L ${STUDIO_PORT}:localhost:${STUDIO_PORT} -p ${SSH_PORT} ${SSH_USER}@${HOST_IP}"
else
  echo "     ssh -N -L ${STUDIO_PORT}:localhost:${STUDIO_PORT} ${SSH_USER}@${HOST_IP}"
fi
echo ""
echo "  2) Open Clover Studio in your local browser:"
echo "     http://localhost:${STUDIO_PORT}"
echo "========================================================================"
