#!/usr/bin/env bash
# =============================================================================
# start.sh — ONE command to launch TokenWise on any AMD GPU server
# =============================================================================
# Usage:
#   chmod +x start.sh
#   FIREWORKS_API_KEY="fw_..." ./start.sh
#
# What it does:
#   1. Installs dependencies (if needed)
#   2. Downloads Qwen2.5-7B model (first time only)
#   3. Starts vLLM on AMD GPU (port 8000)
#   4. Starts Flask web demo (port 8080)
#   5. Starts ngrok tunnel (public URL)
#
# Visit the ngrok URL shown in the terminal to use the web demo.
# =============================================================================
set -euo pipefail

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
CYAN='\033[0;36m'
NC='\033[0m'

log()  { echo -e "${GREEN}[+]${NC} $1"; }
warn() { echo -e "${YELLOW}[!]${NC} $1"; }
err()  { echo -e "${RED}[x]${NC} $1"; }

# ── Config ─────────────────────────────────────────────────────
VLLM_PORT="${VLLM_PORT:-8000}"
WEB_PORT="${WEB_PORT:-8080}"
LOCAL_MODEL="${LOCAL_MODEL:-Qwen/Qwen2.5-7B-Instruct}"
REMOTE_MODEL="${REMOTE_MODEL:-accounts/fireworks/models/deepseek-v4-pro}"
TOKENWISE_DIR="$(cd "$(dirname "$0")/.." && pwd)"
VLLM_PID=""
WEB_PID=""

cleanup() {
    warn "Shutting down..."
    [ -n "$VLLM_PID" ] && kill "$VLLM_PID" 2>/dev/null
    [ -n "$WEB_PID" ] && kill "$WEB_PID" 2>/dev/null
    wait 2>/dev/null
    log "Stopped."
}
trap cleanup EXIT INT TERM

# ── Check API key ──────────────────────────────────────────────
if [ -z "${FIREWORKS_API_KEY:-}" ]; then
    err "FIREWORKS_API_KEY not set."
    echo ""
    echo "  Usage: FIREWORKS_API_KEY=\"fw_...\" $0"
    echo ""
    echo "  Get a key at: https://fireworks.ai"
    exit 1
fi

# ── Check GPU ───────────────────────────────────────────────────
if command -v rocm-smi &>/dev/null; then
    GPU_COUNT=$(rocm-smi --showproductname 2>/dev/null | grep -c "GPU" || echo "unknown")
    log "AMD GPU detected: $GPU_COUNT device(s)"
elif command -v nvidia-smi &>/dev/null; then
    log "NVIDIA GPU detected"
else
    warn "No GPU detected — running in remote-only mode (all tasks → Fireworks API)"
fi

# ── Step 1: Install dependencies ───────────────────────────────
log "Installing Python dependencies..."
cd "$TOKENWISE_DIR"
pip install -q -r requirements.txt 2>&1 | tail -1
pip install -q -e . 2>&1 | tail -1

# ── Step 2: Install ngrok (if not present) ─────────────────────
if ! command -v ngrok &>/dev/null; then
    log "Installing ngrok..."
    wget -q https://bin.equinox.io/c/bNyj1mQVY4c/ngrok-v3-stable-linux-amd64.tgz -O /tmp/ngrok.tgz
    tar -xzf /tmp/ngrok.tgz -C /usr/local/bin 2>/dev/null || tar -xzf /tmp/ngrok.tgz -C /tmp
    [ -f /tmp/ngrok ] && mv /tmp/ngrok /usr/local/bin/ngrok 2>/dev/null || true
    log "ngrok installed"
fi

# ── Step 3: Start vLLM local model ─────────────────────────────
log "Starting vLLM with $LOCAL_MODEL..."
python -m vllm.entrypoints.openai.api_server \
    --model "$LOCAL_MODEL" \
    --host 0.0.0.0 --port "$VLLM_PORT" \
    --gpu-memory-utilization 0.90 \
    --dtype auto --max-model-len 8192 \
    > /tmp/vllm.log 2>&1 &
VLLM_PID=$!

# Wait for vLLM to be ready (up to 5 min)
log "Waiting for vLLM to load model (this may take 2-5 minutes first time)..."
for i in $(seq 1 150); do
    if curl -s http://127.0.0.1:$VLLM_PORT/health >/dev/null 2>&1; then
        log "vLLM ready! (port $VLLM_PORT)"
        break
    fi
    if ! kill -0 "$VLLM_PID" 2>/dev/null; then
        err "vLLM process died. Check /tmp/vllm.log"
        cat /tmp/vllm.log | tail -20
        exit 1
    fi
    sleep 2
    [ $((i % 15)) -eq 0 ] && log "  still loading... (${i}/150)"
done

# ── Step 4: Start web demo ─────────────────────────────────────
log "Starting web demo on port $WEB_PORT..."
cd "$TOKENWISE_DIR"
VLLM_HOST=127.0.0.1 VLLM_PORT=$VLLM_PORT \
FIREWORKS_API_KEY="$FIREWORKS_API_KEY" \
REMOTE_MODEL="$REMOTE_MODEL" \
python demo/web_demo.py --port "$WEB_PORT" --host 0.0.0.0 \
    > /tmp/tokenwise_web.log 2>&1 &
WEB_PID=$!

sleep 2
if curl -s http://127.0.0.1:$WEB_PORT/api/health >/dev/null 2>&1; then
    log "Web demo ready! (port $WEB_PORT)"
else
    err "Web demo failed to start. Check /tmp/tokenwise_web.log"
    cat /tmp/tokenwise_web.log | tail -10
    exit 1
fi

# ── Step 5: Start ngrok ────────────────────────────────────────
log "Starting ngrok tunnel..."
ngrok http "$WEB_PORT" --log=stdout > /tmp/ngrok.log 2>&1 &
NGROK_PID=$!

sleep 3
NGROK_URL=$(curl -s http://127.0.0.1:4040/api/tunnels 2>/dev/null | python3 -c "import json,sys; print(json.load(sys.stdin)['tunnels'][0]['public_url'])" 2>/dev/null || echo "")

# ── Done ────────────────────────────────────────────────────────
echo ""
echo -e "${CYAN}============================================${NC}"
echo -e "${CYAN}  TokenWise is running!${NC}"
echo -e "${CYAN}============================================${NC}"
echo ""
echo -e "  Local vLLM:  ${GREEN}http://127.0.0.1:${VLLM_PORT}${NC}"
echo -e "  Web demo:    ${GREEN}http://127.0.0.1:${WEB_PORT}${NC}"
if [ -n "$NGROK_URL" ]; then
    echo -e "  Public URL:  ${GREEN}${NGROK_URL}${NC}"
else
    echo -e "  Public URL:  ${RED}ngrok not configured${NC}"
    echo -e "               Run: ngrok http $WEB_PORT"
fi
echo ""
echo -e "  Press ${YELLOW}Ctrl+C${NC} to stop everything."
echo ""

# Keep running until Ctrl+C
wait
