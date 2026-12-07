#!/bin/zsh
# Zero-Downtime Blue-Green Rollout for ai-copilot-rs (:8790 -> :8791 / :8792)
#
# Flow:
#   1. Incremental `cargo build --release` (skipped with --no-build)
#   2. Ensures bg-proxy is serving :8790 and detects active slot (8791 vs 8792)
#   3. Copies binary to isolated slot path and starts standby ai-copilot-rs on standby port
#      (connects to already-warm /tmp/ai-dj-gpu-worker.sock in <1ms -> <0.2s boot!)
#   4. Polls standby /api/health until ready
#   5. Calls POST http://127.0.0.1:8790/_bg/switch?port=<standby> (health check + atomic flip + drain)
#   6. Cleanly stops drained old backend PID (ZERO dropped requests!)
#
# Usage:
#   rollout_copilot.sh                 # Full zero-downtime build + blue-green rollout
#   rollout_copilot.sh --no-build      # Rollout existing target/release/ai-copilot-rs binary
#   rollout_copilot.sh --status        # Inspect GPU daemon, bg-proxy, and active/standby slots
#   rollout_copilot.sh --bootstrap     # One-time cutover: start GPU daemon + slot 8791 + bg-proxy :8790
#   rollout_copilot.sh --ensure-gpu    # Start persistent gpu_worker_server.py if not running

set -euo pipefail

ROOT=${0:A:h:h}
PROXY_DIR="$ROOT/tools/bg-proxy"
PROXY_BIN="$PROXY_DIR/target/release/bg-proxy"
COPILOT_BIN="$ROOT/target/release/ai-copilot-rs"
GPU_DAEMON_SCRIPT="$ROOT/gpu_worker_server.py"
PYTHON_BIN="/tmp/dj-ml-venv/bin/python"
GPU_SOCK="${AI_DJ_GPU_SOCK:-/tmp/ai-dj-gpu-worker.sock}"

PROXY_PORT=8790
BLUE_PORT=8791
GREEN_PORT=8792
DRAIN_TIMEOUT_MS=15000

DO_BUILD=1
MODE="rollout"
ENSURE_GPU=0
WAIT_GPU_READY=0

while (( $# )); do
  case "$1" in
    --no-build) DO_BUILD=0 ;;
    --status) MODE="status" ;;
    --bootstrap) MODE="bootstrap" ;;
    --ensure-gpu) ENSURE_GPU=1 ;;
    --wait-gpu) WAIT_GPU_READY=1 ;;
    -h|--help)
      sed -n '2,20p' "$0"
      exit 0
      ;;
    *) print -u2 "Unknown option: $1"; exit 2 ;;
  esac
  shift
done

now_ms() {
  python3 -c 'import time; print(int(time.time() * 1000))'
}

gpu_ping() {
  python3 - "$GPU_SOCK" <<'PY' 2>/dev/null || return 1
import json, socket, sys
with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
    s.settimeout(1.0)
    s.connect(sys.argv[1])
    s.sendall(b'{"cmd":"ping"}\n')
    d = json.loads(s.recv(4096).decode().strip().splitlines()[0])
    assert d.get("ok") and d.get("ready")
    print(json.dumps(d))
PY
}

ensure_gpu_daemon() {
  if gpu_ping >/dev/null 2>&1; then
    print "[rollout] GPU worker daemon already warm at $GPU_SOCK"
    return 0
  fi
  print "[rollout] Starting persistent GPU worker daemon ($GPU_DAEMON_SCRIPT)..."
  local t0
  t0=$(now_ms)
  nohup "$PYTHON_BIN" -u "$GPU_DAEMON_SCRIPT" --socket "$GPU_SOCK" \
    >/tmp/ai-dj-gpu-worker.log 2>&1 </dev/null &
  local waited=0
  while (( waited < 60000 )); do
    if gpu_ping >/dev/null 2>&1; then
      local t1
      t1=$(now_ms)
      print "[rollout] GPU worker daemon READY in $(( t1 - t0 ))ms at $GPU_SOCK"
      return 0
    fi
    sleep 0.25
    waited=$(( waited + 250 ))
  done
  print -u2 "[rollout] ERROR: GPU worker daemon did not become ready within 60s (see /tmp/ai-dj-gpu-worker.log)"
  return 1
}

ensure_proxy_built() {
  if [[ ! -x "$PROXY_BIN" ]]; then
    print "[rollout] Building bg-proxy..."
    cargo build --release --manifest-path "$PROXY_DIR/Cargo.toml"
  fi
}

wait_backend_health() {
  local port="$1"
  local timeout_ms="${2:-30000}"
  local waited=0
  while (( waited < timeout_ms )); do
    local resp
    if resp=$(curl -fsS --max-time 1 "http://127.0.0.1:${port}/api/health" 2>/dev/null); then
      if python3 - "$resp" "$WAIT_GPU_READY" <<'PY' 2>/dev/null
import json, sys
d = json.loads(sys.argv[1])
need_gpu = sys.argv[2] == "1"
assert d.get("ok") is True
if need_gpu:
    assert d.get("gpu_worker_ready") is True
PY
      then
        print -r -- "$resp"
        return 0
      fi
    fi
    sleep 0.05
    waited=$(( waited + 50 ))
  done
  return 1
}

stop_slot_pid() {
  local port="$1"
  local pidfile="/tmp/ai-copilot-${port}.pid"
  local pid=""
  if [[ -f "$pidfile" ]]; then
    pid=$(cat "$pidfile" 2>/dev/null || true)
  fi
  if [[ -z "$pid" ]]; then
    pid=$(lsof -tiTCP:"$port" -sTCP:LISTEN 2>/dev/null | head -n 1 || true)
  fi
  if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
    kill -TERM "$pid" 2>/dev/null || true
    for _ in {1..50}; do
      kill -0 "$pid" 2>/dev/null || break
      sleep 0.1
    done
    if kill -0 "$pid" 2>/dev/null; then
      kill -KILL "$pid" 2>/dev/null || true
    fi
    print "[rollout] Stopped drained backend on :${port} (pid=${pid})"
  fi
  rm -f "$pidfile"
}

start_slot() {
  local port="$1"
  local slot_bin="/tmp/ai-copilot-slot-${port}"
  local pidfile="/tmp/ai-copilot-${port}.pid"
  local logfile="/tmp/ai-copilot-${port}.log"

  stop_slot_pid "$port" >/dev/null 2>&1 || true

  cp -f "$COPILOT_BIN" "${slot_bin}.new"
  chmod +x "${slot_bin}.new"
  mv -f "${slot_bin}.new" "$slot_bin"

  AI_DJ_GPU_SOCK="$GPU_SOCK" nohup "$slot_bin" --port "$port" \
    >"$logfile" 2>&1 </dev/null &
  local pid=$!
  echo "$pid" > "$pidfile"
  print "[rollout] Started ai-copilot-rs slot :${port} (pid=${pid}, log=${logfile})"
}

if [[ "$MODE" == "status" ]]; then
  print "=== AI-DJ Zero-Downtime Stack Status ==="
  if g=$(gpu_ping); then
    print "GPU Daemon ($GPU_SOCK): WARM $g"
  else
    print "GPU Daemon ($GPU_SOCK): NOT RUNNING"
  fi
  if st=$(curl -fsS --max-time 1 "http://127.0.0.1:${PROXY_PORT}/_bg/status" 2>/dev/null); then
    print "BG Proxy (:${PROXY_PORT}): ACTIVE $st"
  else
    if h=$(curl -fsS --max-time 1 "http://127.0.0.1:${PROXY_PORT}/api/health" 2>/dev/null); then
      print "Port :${PROXY_PORT}: DIRECT ai-copilot-rs (no bg-proxy yet) $h"
    else
      print "Port :${PROXY_PORT}: DOWN"
    fi
  fi
  for p in $BLUE_PORT $GREEN_PORT; do
    if h=$(curl -fsS --max-time 1 "http://127.0.0.1:${p}/api/health" 2>/dev/null); then
      print "Slot :${p}: UP $h"
    else
      print "Slot :${p}: IDLE"
    fi
  done
  exit 0
fi

if [[ "$MODE" == "bootstrap" ]]; then
  ensure_proxy_built
  if (( DO_BUILD )); then
    print "[bootstrap] Building ai-copilot-rs --release..."
    cargo build --release --manifest-path "$ROOT/Cargo.toml"
  fi
  ensure_gpu_daemon

  # Check if bg-proxy is already live on :8790
  if curl -fsS --max-time 1 "http://127.0.0.1:${PROXY_PORT}/_bg/status" >/dev/null 2>&1; then
    print "[bootstrap] bg-proxy already active on :${PROXY_PORT}; run without --bootstrap for zero-downtime rollout."
    exit 0
  fi

  # Pre-start blue slot (:8791) and verify healthy BEFORE stopping legacy direct :8790
  start_slot "$BLUE_PORT"
  if ! h=$(wait_backend_health "$BLUE_PORT" 30000); then
    print -u2 "[bootstrap] ERROR: slot :${BLUE_PORT} failed health check (see /tmp/ai-copilot-${BLUE_PORT}.log)"
    exit 1
  fi
  print "[bootstrap] Blue slot :${BLUE_PORT} healthy: $h"

  # Briefly stop standalone direct :8790 and immediately bind bg-proxy on :8790 -> :8791
  old_pid=$(lsof -tiTCP:"${PROXY_PORT}" -sTCP:LISTEN 2>/dev/null | head -n 1 || true)
  if [[ -n "$old_pid" ]]; then
    print "[bootstrap] Stopping legacy standalone listener on :${PROXY_PORT} (pid=${old_pid}) for one-time proxy cutover..."
    kill -TERM "$old_pid" 2>/dev/null || true
    for _ in {1..40}; do
      kill -0 "$old_pid" 2>/dev/null || break
      sleep 0.05
    done
  fi

  nohup "$PROXY_BIN" --listen "127.0.0.1:${PROXY_PORT}" --backend "$BLUE_PORT" \
    >/tmp/ai-copilot-bg-proxy.log 2>&1 </dev/null &
  echo "$!" > /tmp/ai-copilot-bg-proxy.pid
  sleep 0.1
  st=$(curl -fsS --max-time 2 "http://127.0.0.1:${PROXY_PORT}/_bg/status")
  print "[bootstrap] DONE! bg-proxy live on :${PROXY_PORT} -> :${BLUE_PORT}: $st"
  exit 0
fi

# ==================== ZERO-DOWNTIME BLUE-GREEN ROLLOUT ====================
t_total0=$(now_ms)
build_ms=0

if (( DO_BUILD )); then
  t_b0=$(now_ms)
  print "[rollout] Building ai-copilot-rs (cargo build --release)..."
  cargo build --release --manifest-path "$ROOT/Cargo.toml"
  t_b1=$(now_ms)
  build_ms=$(( t_b1 - t_b0 ))
  print "[rollout] Cargo build finished in ${build_ms}ms"
fi

if (( ENSURE_GPU )); then
  ensure_gpu_daemon
elif gpu_ping >/dev/null 2>&1; then
  print "[rollout] Persistent GPU daemon WARM at $GPU_SOCK (0ms model load!)"
else
  print -u2 "[rollout] Note: GPU daemon not running at $GPU_SOCK (standby will fall back to child worker; pass --ensure-gpu to warm daemon)."
fi

proxy_status=$(curl -fsS --max-time 2 "http://127.0.0.1:${PROXY_PORT}/_bg/status" 2>/dev/null || true)
if [[ -z "$proxy_status" ]]; then
  print -u2 "[rollout] ERROR: bg-proxy is not listening on :${PROXY_PORT}."
  print -u2 "          Run one-time cutover: $0 --bootstrap"
  exit 1
fi

ACTIVE_PORT=$(python3 - "$proxy_status" <<'PY'
import json, sys
print(int(json.loads(sys.argv[1])["active_port"]))
PY
)
if [[ "$ACTIVE_PORT" == "$BLUE_PORT" ]]; then
  STANDBY_PORT=$GREEN_PORT
else
  STANDBY_PORT=$BLUE_PORT
fi

print "[rollout] Active slot=:${ACTIVE_PORT} -> Deploying standby slot=:${STANDBY_PORT}"

t_boot0=$(now_ms)
start_slot "$STANDBY_PORT"

if ! health_json=$(wait_backend_health "$STANDBY_PORT" 30000); then
  print -u2 "[rollout] ERROR: Standby :${STANDBY_PORT} failed health check; keeping :${ACTIVE_PORT} active!"
  stop_slot_pid "$STANDBY_PORT"
  exit 1
fi
t_boot1=$(now_ms)
boot_ms=$(( t_boot1 - t_boot0 ))
print "[rollout] Standby :${STANDBY_PORT} READY in ${boot_ms}ms: $health_json"

# Atomically flip traffic and drain in-flight requests on old slot!
t_sw0=$(now_ms)
switch_resp=$(curl -fsS --max-time 25 -X POST \
  "http://127.0.0.1:${PROXY_PORT}/_bg/switch?port=${STANDBY_PORT}&drain_timeout_ms=${DRAIN_TIMEOUT_MS}")
t_sw1=$(now_ms)
switch_ms=$(( t_sw1 - t_sw0 ))

print "[rollout] Atomic switch complete in ${switch_ms}ms: $switch_resp"

# Stop old drained backend
stop_slot_pid "$ACTIVE_PORT"

t_total1=$(now_ms)
total_ms=$(( t_total1 - t_total0 ))
print "[rollout] ZERO-DOWNTIME ROLLOUT COMPLETE: active=:${STANDBY_PORT} build=${build_ms}ms boot=${boot_ms}ms switch+drain=${switch_ms}ms total=${total_ms}ms"
