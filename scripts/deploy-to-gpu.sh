#!/usr/bin/env bash
# =============================================================================
# deploy-to-gpu.sh — Copy TokenWise to AMD MI300X GPU server & start it
# =============================================================================
#
# USAGE (run from your laptop):
#   chmod +x scripts/deploy-to-gpu.sh
#   ./scripts/deploy-to-gpu.sh user@gpu-server.example.com
#
# WHAT IT DOES:
#   1. Rsyncs the project to the GPU server
#   2. SSHes in and starts vLLM + web demo via docker compose
#   3. Prints the demo URL
# =============================================================================

set -euo pipefail

GPU_SERVER="${1:?Usage: $0 user@gpu-server-hostname}"
PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
REMOTE_DIR="~/tokenwise"

echo "============================================"
echo " TokenWise — Deploy to GPU Server"
echo "============================================"
echo " Server:  $GPU_SERVER"
echo " Source:  $PROJECT_DIR"
echo " Target:  $REMOTE_DIR"
echo ""

# ── Step 1: Copy files ──────────────────────────────────────────
echo "[1/5] Copying project files..."
rsync -avz --progress \
    --exclude '__pycache__' \
    --exclude '*.pyc' \
    --exclude '.pytest_cache' \
    --exclude 'cache/responses/*' \
    --exclude '.git' \
    --exclude '*.egg-info' \
    "$PROJECT_DIR/" \
    "$GPU_SERVER:$REMOTE_DIR/"

# ── Step 2: Set up env ─────────────────────────────────────────
echo ""
echo "[2/5] Setting environment..."

ssh "$GPU_SERVER" "bash -s" << 'ENDSSH'
cd ~/tokenwise

# Create .env file if API key is set locally
if [ -n "${FIREWORKS_API_KEY:-}" ]; then
    echo "FIREWORKS_API_KEY=$FIREWORKS_API_KEY" > .env
    echo "✅ .env created with API key"
else
    echo "⚠️  FIREWORKS_API_KEY not set. Remote calls will fail until added."
    echo "# Add your key: export FIREWORKS_API_KEY=fw_..." > .env
fi
ENDSSH

# ── Step 3: Install deps (skip if docker) ───────────────────────
echo ""
echo "[3/5] Choose run mode:"
echo "  [D]ocker compose (recommended — includes vLLM)"
echo "  [N]ative (pip install — vLLM must already be running)"
echo "  [W]eb-only (no vLLM, remote API only)"
read -p "Choice [D/n/w]: " MODE
MODE=${MODE:-D}

case "$MODE" in
    [Dd]*)
        # ── Docker mode ──
        echo ""
        echo "[4/5] Starting Docker containers..."
        ssh "$GPU_SERVER" "cd ~/tokenwise && docker compose up -d --build"

        echo ""
        echo "[5/5] Checking status..."
        ssh "$GPU_SERVER" "cd ~/tokenwise && docker compose ps"
        ;;

    [Nn]*)
        # ── Native mode ──
        echo ""
        echo "[4/5] Installing Python dependencies..."
        ssh "$GPU_SERVER" "cd ~/tokenwise && pip install -e ."

        echo ""
        echo "[5/5] Starting vLLM + web demo..."
        ssh "$GPU_SERVER" "cd ~/tokenwise && nohup python local/server.py > logs/vllm.log 2>&1 &"
        sleep 5
        ssh "$GPU_SERVER" "cd ~/tokenwise && nohup python demo/web_demo.py --port 8080 --host 0.0.0.0 > logs/web.log 2>&1 &"
        ;;

    [Ww]*)
        # ── Web-only mode ──
        echo ""
        echo "[4/5] Starting web demo (no vLLM)..."
        ssh "$GPU_SERVER" "cd ~/tokenwise && nohup python demo/web_demo.py --port 8080 --host 0.0.0.0 > web.log 2>&1 &"
        ;;
esac

# ── Done ─────────────────────────────────────────────────────────
echo ""
echo "============================================"
echo " DEPLOY COMPLETE"
echo "============================================"
echo " Web demo:  http://GPU_SERVER_IP:8080"
echo ""
echo " Quick check:"
echo "   ssh $GPU_SERVER"
echo "   curl http://localhost:8080/api/health"
echo ""
echo " To stop:"
echo "   ssh $GPU_SERVER 'cd ~/tokenwise && docker compose down'"
echo "============================================"
