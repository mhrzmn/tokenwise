# TokenWise: Hybrid Token-Efficient Routing Agent

**AMD Developer Hackathon: ACT II — Track 1**

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![ROCm](https://img.shields.io/badge/ROCm-6.0+-red.svg)](https://www.amd.com/en/products/software/rocm.html)
[![vLLM](https://img.shields.io/badge/vLLM-latest-green.svg)](https://github.com/vllm-project/vllm)
[![License](https://img.shields.io/badge/license-MIT-purple.svg)](LICENSE)

> An intelligent AI agent that minimizes token costs by dynamically routing tasks between a local model (0 tokens — GPU or CPU) and Fireworks AI remote models (DeepSeek V4 Pro). Uses semantic embeddings + heuristics to classify every task in real time — with built-in self-eval accuracy checks so quality never suffers.

---

## Quick Start (one command)

```bash
# Clone & launch everything
GIT_SSL_NO_VERIFY=1 git clone https://github.com/mhrzmn/tokenwise.git
cd tokenwise
FIREWORKS_API_KEY="fw_..." ./start.sh
```

What it does: installs deps, starts vLLM on AMD GPU, starts web demo, creates ngrok public URL.

---

## Manual Setup (step by step — what actually works)

### Prerequisites
- Python 3.10+
- Fireworks AI API key from https://fireworks.ai
- ngrok account (free) from https://ngrok.com

### Step 1 — Clone and install
```bash
GIT_SSL_NO_VERIFY=1 git clone https://github.com/mhrzmn/tokenwise.git
cd tokenwise
pip install -r requirements.txt
pip install -e .
```

### Step 2 — Start local model (CPU)
```bash
# Install model dependencies (one time)
pip install transformers torch

# Start CPU model server (first run downloads ~1GB model, ~2 min)
nohup python local/cpu_server.py \
  --model Qwen/Qwen2.5-0.5B-Instruct \
  --port 8000 > /tmp/cpu.log 2>&1 &

# Wait for it to be ready
curl -s --retry 30 --retry-delay 2 http://127.0.0.1:8000/health
```

### Step 3 — Start web demo
```bash
FIREWORKS_API_KEY="fw_..." \
VLLM_HOST=127.0.0.1 VLLM_PORT=8000 \
LOCAL_MODEL="Qwen/Qwen2.5-0.5B-Instruct" \
REMOTE_MODEL="accounts/fireworks/models/deepseek-v4-pro" \
python demo/web_demo.py --port 8080 --host 0.0.0.0
```

### Step 4 — Expose to internet (another terminal)
```bash
ngrok config add-authtoken YOUR_NGROK_TOKEN   # first time only
ngrok http 8080
```

Open the ngrok URL (https://xxxx.ngrok-free.app) in any browser.

---

## How Routing Works

```
User Task → Classifier (14 types) → Router → Local CPU model (0 tokens)
                                         ↘ Remote DeepSeek V4 Pro
                                         
Local response → Self-Eval Check → PASS → return to user
                                 → FAIL → auto-fallback to remote
```

- **Simple tasks** (Q&A, classification, summarization) → local CPU model, zero tokens
- **Complex tasks** (math, code, reasoning) → DeepSeek V4 Pro via Fireworks AI
- **Self-eval** catches bad local answers and automatically escalates

---

## Web Demo

Open the ngrok URL. You'll see:

| Tab | What it does |
|-----|-------------|
| **Free Input** | Type any task → **Analyze** (classify only, free) or **Run** (full pipeline) |
| **Sample Tasks** | All 10 AMD Track 1 tasks as clickable cards |
| **Dashboard** | Live token savings, local/remote ratio, cost, latency |

---

## Sample Tasks (AMD Track 1)

| ID | Type | Prompt |
|----|------|--------|
| T01, T01b, T01c | Factual Knowledge | RGB primaries, ML vs DL, RAM vs ROM |
| T02, T02b | Math Reasoning | Warehouse inventory, cookie recipe |
| T03, T03b | Sentiment | Customer review, tweet sentiment |
| T04, T04b | Summarization | Healthcare ML, remote work |
| T05 | NER | Extract entities from text |

---

## CLI

```bash
python main.py web              # Start web demo
python main.py run -p "prompt"  # Single task
python main.py bench            # Benchmark
python -m tests.test_sample_tasks --dry-run   # Classify all 10 tasks
```

---

## Project Structure

```
tokenwise/
├── agent.py               # Orchestrator: classify → route → execute → self-eval
├── main.py                # CLI
├── start.sh               # One-command GPU launcher
├── start-remote.sh        # CPU/remote launcher
├── config/settings.py     # Configuration
├── router/
│   ├── classifier.py      # 14 task types via embeddings
│   └── engine.py          # Weighted routing decisions
├── local/
│   ├── client.py          # OpenAI-compatible local client
│   ├── server.py          # vLLM manager
│   └── cpu_server.py      # CPU model server (no GPU needed)
├── remote/client.py       # Fireworks AI client
├── cache/semantic_cache.py
├── tasks/definitions.yaml # 14 task definitions
├── demo/
│   ├── web_demo.py        # Flask web UI (binds 0.0.0.0)
│   └── app.py             # Gradio (optional)
├── tests/
│   ├── test_sample_tasks.py   # 10 official tasks
│   └── test_router.py
├── scripts/
│   ├── make_slides.py     # PowerPoint generator
│   └── deploy-to-gpu.sh
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── README.md
```

---

## Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `FIREWORKS_API_KEY` | *(required)* | Fireworks AI API key |
| `REMOTE_MODEL` | `deepseek-v4-pro` | Remote model |
| `VLLM_HOST` | `127.0.0.1` | Local model host (set `""` to skip) |
| `VLLM_PORT` | `8000` | Local model port |
| `LOCAL_MODEL` | `Qwen/Qwen2.5-7B-Instruct` | Local model name |

---

## License

MIT. See [LICENSE](LICENSE).
