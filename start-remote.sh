#!/usr/bin/env bash
# =============================================================================
# start-remote.sh — Launch TokenWise (remote-only or CPU-local mode)
# =============================================================================
# Usage:
#   FIREWORKS_API_KEY="fw_..." ./start-remote.sh           # Remote only
#   FIREWORKS_API_KEY="fw_..." ./start-remote.sh --cpu     # With CPU local model
# =============================================================================
set -euo pipefail

GREEN='\033[0;32m'; CYAN='\033[0;36m'; YELLOW='\033[1;33m'; NC='\033[0m'
log() { echo -e "${GREEN}[+]${NC} $1"; }
warn() { echo -e "${YELLOW}[!]${NC} $1"; }

FIREWORKS_API_KEY="${FIREWORKS_API_KEY:?Set FIREWORKS_API_KEY env var}"
WEB_PORT="${WEB_PORT:-8080}"
LOCAL_PORT="${LOCAL_PORT:-8000}"
REMOTE_MODEL="${REMOTE_MODEL:-accounts/fireworks/models/deepseek-v4-pro}"
CPU_MODEL="${CPU_MODEL:-Qwen/Qwen2.5-0.5B-Instruct}"
USE_CPU=false
TOKENWISE_DIR="$(cd "$(dirname "$0")/.." && pwd)"

# Parse args
for arg in "$@"; do
    case "$arg" in
        --cpu) USE_CPU=true ;;
        --model=*) CPU_MODEL="${arg#*=}" ;;
    esac
done

cd "$TOKENWISE_DIR"
WEB_PID=""
CPU_PID=""

cleanup() {
    [ -n "$WEB_PID" ] && kill "$WEB_PID" 2>/dev/null
    [ -n "$CPU_PID" ] && kill "$CPU_PID" 2>/dev/null
    wait 2>/dev/null
}
trap cleanup EXIT INT TERM

# ── Install ───────────────────────────────────────────────────
log "Installing dependencies..."
pip install -q -r requirements.txt 2>/dev/null
pip install -q -e . 2>/dev/null

# ── Install ngrok ─────────────────────────────────────────────
if ! command -v ngrok &>/dev/null; then
    log "Installing ngrok..."
    wget -q https://bin.equinox.io/c/bNyj1mQVY4c/ngrok-v3-stable-linux-amd64.tgz -O /tmp/ngrok.tgz
    tar -xzf /tmp/ngrok.tgz -C /usr/local/bin 2>/dev/null || tar -xzf /tmp/ngrok.tgz -C /tmp
    [ -f /tmp/ngrok ] && mv /tmp/ngrok /usr/local/bin/ngrok 2>/dev/null || true
fi

# ── Step 1: Start CPU model (if --cpu) ────────────────────────
if $USE_CPU; then
    log "Starting CPU local model: $CPU_MODEL"
    pip install -q transformers torch 2>/dev/null

    # Pre-download the model (background)
    python -c "from transformers import AutoTokenizer; AutoTokenizer.from_pretrained('$CPU_MODEL')" &

    python local/cpu_server.py --model "$CPU_MODEL" --port "$LOCAL_PORT" --host 0.0.0.0 \
        > /tmp/cpu_model.log 2>&1 &
    CPU_PID=$!

    log "Waiting for CPU model to load (1-2 minutes first time)..."
    for i in $(seq 1 120); do
        if curl -s http://127.0.0.1:$LOCAL_PORT/health >/dev/null 2>&1; then
            log "CPU model ready on port $LOCAL_PORT"
            break
        fi
        [ $((i % 15)) -eq 0 ] && log "  still loading... (${i}/120)"
        sleep 2
    done

    VLLM_ENV="VLLM_HOST=127.0.0.1 VLLM_PORT=$LOCAL_PORT LOCAL_MODEL=$CPU_MODEL"
else
    VLLM_ENV="VLLM_HOST="  # No local model
fi

# ── Step 2: Start web demo ────────────────────────────────────
log "Starting web demo on port $WEB_PORT..."
FIREWORKS_API_KEY="$FIREWORKS_API_KEY" \
REMOTE_MODEL="$REMOTE_MODEL" \
$VLLM_ENV \
python demo/web_demo.py --port "$WEB_PORT" --host 0.0.0.0 \
    > /tmp/tokenwise.log 2>&1 &
WEB_PID=$!

sleep 2
curl -s http://127.0.0.1:$WEB_PORT/api/health >/dev/null || {
    echo "FAILED — check /tmp/tokenwise.log"; cat /tmp/tokenwise.log | tail -10; exit 1
}
log "Web demo ready!"

# ── Step 3: ngrok ─────────────────────────────────────────────
log "Starting ngrok..."
ngrok http "$WEB_PORT" --log=stdout > /tmp/ngrok.log 2>&1 &
sleep 3
NGROK_URL=$(curl -s http://127.0.0.1:4040/api/tunnels 2>/dev/null | python3 -c "import json,sys; print(json.load(sys.stdin)['tunnels'][0]['public_url'])" 2>/dev/null || echo "")

echo ""
echo -e "${CYAN}============================================${NC}"
echo -e "${CYAN}  TokenWise${NC}"
echo -e "${CYAN}============================================${NC}"
if $USE_CPU; then
    echo -e "  CPU Model: ${GREEN}$CPU_MODEL${NC} (port $LOCAL_PORT)"
fi
echo -e "  Remote:    ${GREEN}$REMOTE_MODEL${NC}"
[ -n "$NGROK_URL" ] && echo -e "  ${GREEN}${NGROK_URL}${NC}"
echo -e "  ${YELLOW}Ctrl+C${NC} to stop."
echo ""

wait
