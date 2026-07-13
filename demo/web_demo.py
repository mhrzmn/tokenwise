"""
TokenWise Web Demo — Clean, modern web interface for hackathon judges.

One-file Flask app that serves both the API and the frontend.
Pre-loaded with the 10 AMD Hackathon Track 1 sample tasks.

Usage:
    python demo/web_demo.py              # http://localhost:7860
    python demo/web_demo.py --port 8080  # Custom port

Requires: FIREWORKS_API_KEY env var set for live responses
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import time
import threading
import logging
from pathlib import Path
from typing import Optional

# Allow running from project root
_PKG = Path(__file__).resolve().parent.parent
if str(_PKG.parent) not in sys.path:
    sys.path.insert(0, str(_PKG.parent))

from flask import Flask, jsonify, request, send_from_directory
from tokenwise.agent import TokenWiseAgent, AgentResponse
from tokenwise.router.engine import RoutingEngine, RoutingDecision
from tokenwise.router.classifier import TaskClassifier
from tokenwise.config.settings import get_config

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("web-demo")

# ────────────────────────────────────────────────────────────────
# Sample Tasks (AMD Hackathon Track 1 official list)
# ────────────────────────────────────────────────────────────────

SAMPLE_TASKS = [
    {
        "id": "T01", "type": "factual_knowledge", "icon": "book-open",
        "prompt": "Name the three primary colors in the RGB color model and briefly explain why displays use RGB instead of RYB.",
        "expected": "Identifies red, green, blue as primary colors; explains additive color mixing for displays vs subtractive RYB for pigments."
    },
    {
        "id": "T01b", "type": "factual_knowledge", "icon": "brain",
        "prompt": "What is the difference between machine learning and deep learning? Briefly explain how each works.",
        "expected": "ML = algorithms learning from data; DL = subset using multi-layer neural networks. Clear subset relationship."
    },
    {
        "id": "T01c", "type": "factual_knowledge", "icon": "cpu",
        "prompt": "Explain the difference between RAM and ROM in a computer. What is each type used for?",
        "expected": "RAM = volatile, fast, temporary; ROM = non-volatile, permanent firmware/BIOS. Distinguish volatility, speed, use case."
    },
    {
        "id": "T02", "type": "math", "icon": "calculator",
        "prompt": "A warehouse starts with 2,400 units. In Q1 it sells 37% of stock. In Q2 it restocks 800 units. In Q3 it sells 640 units. How many units remain at the end of Q3?",
        "expected": "1672 units: 2400-888=1512, +800=2312, -640=1672."
    },
    {
        "id": "T02b", "type": "math", "icon": "calculator",
        "prompt": "A recipe requires 3/4 cup of sugar for 12 cookies. How much sugar is needed for 30 cookies? If sugar costs $2.40 per cup, what is the total cost of sugar for 30 cookies?",
        "expected": "1.875 cups needed; total cost = $4.50."
    },
    {
        "id": "T03", "type": "classification", "icon": "heart",
        "prompt": "Classify the sentiment of this customer review as Positive, Negative, or Neutral and give a one-sentence reason: 'The product arrived two days late and the packaging was damaged, but the item worked perfectly and customer support resolved my complaint within an hour.'",
        "expected": "Mixed/Neutral/Positive (NOT Negative). Reason acknowledges both negative and positive."
    },
    {
        "id": "T03b", "type": "classification", "icon": "heart",
        "prompt": "Classify the sentiment of this tweet as Positive, Negative, or Neutral and give a one-sentence reason: 'Just got my order. Box was dented and the manual was missing, but honestly the device itself is flawless and set up in under 5 minutes.'",
        "expected": "Mixed/Neutral/Positive (NOT Negative). Reason acknowledges both sides."
    },
    {
        "id": "T04", "type": "summarization", "icon": "file-text",
        "prompt": "Summarize the following passage in exactly two sentences:\n\n'Machine learning is increasingly deployed in healthcare for diagnosis, treatment planning, and patient monitoring. These systems analyse medical images, predict patient deterioration, and spot patterns in electronic health records that might be missed by human clinicians. However, concerns remain about model interpretability, data privacy, liability when errors occur, and the potential for algorithmic bias to worsen existing healthcare disparities. Regulatory frameworks are still catching up with the pace of deployment, creating uncertainty for healthcare providers and technology developers alike.'",
        "expected": "Exactly 2 sentences capturing both ML healthcare opportunities AND challenges (bias, privacy, regulation)."
    },
    {
        "id": "T04b", "type": "summarization", "icon": "file-text",
        "prompt": "Summarize the following passage in exactly three bullet points, each no longer than 15 words:\n\n'Remote work has transformed how companies operate globally. Employees gain flexibility and reduced commute times, leading to reported improvements in work-life balance. However, challenges persist around collaboration, company culture, and the blurring of personal and professional boundaries. Organisations are responding by investing in digital collaboration tools and rethinking office space as a hub for social and creative work rather than daily attendance.'",
        "expected": "Exactly 3 bullets, each <=15 words. Cover: (1) benefits, (2) challenges, (3) org response."
    },
    {
        "id": "T05", "type": "named_entity_recognition", "icon": "tag",
        "prompt": "Extract all named entities from the following text and label each as PERSON, ORGANIZATION, LOCATION, or DATE:\n\n'On March 15 2023, Sundar Pichai announced that Google would open a new AI research lab in Zurich, partnering with ETH Zurich to focus on large language model safety.'",
        "expected": "5 entities: Sundar Pichai(PERSON), March 15 2023(DATE), Google(ORG), Zurich(LOC), ETH Zurich(ORG)."
    },
]


# ────────────────────────────────────────────────────────────────
# Flask app + API
# ────────────────────────────────────────────────────────────────

app = Flask(__name__, static_folder=None)

_config = get_config()
_agent: Optional[TokenWiseAgent] = None
_router: Optional[RoutingEngine] = None
_classifier: Optional[TaskClassifier] = None

# Background event loop for running async agent
_loop: Optional[asyncio.AbstractEventLoop] = None


def get_loop():
    global _loop
    if _loop is None:
        _loop = asyncio.new_event_loop()
        thread = threading.Thread(target=_loop.run_forever, daemon=True)
        thread.start()
    return _loop


def get_agent():
    global _agent
    if _agent is None:
        _agent = TokenWiseAgent()
    return _agent


def get_router():
    global _router
    if _router is None:
        _router = RoutingEngine()
    return _router


def get_classifier():
    global _classifier
    if _classifier is None:
        _classifier = TaskClassifier()
    return _classifier


# ── API Routes ──

@app.route("/api/health")
def health():
    return jsonify({"status": "ok", "model": _config.remote.model_name})


@app.route("/api/samples")
def samples():
    """Return the list of sample tasks."""
    return jsonify(SAMPLE_TASKS)


@app.route("/api/classify", methods=["POST"])
def classify():
    """Classify a prompt and return routing decision (no API call)."""
    data = request.get_json()
    prompt = data.get("prompt", "").strip()
    if not prompt:
        return jsonify({"error": "Missing prompt"}), 400

    router = get_router()
    classifier = get_classifier()

    features = classifier.classify(prompt)
    decision = router.route(prompt)
    stats = get_agent().get_session_summary()

    return jsonify({
        "task_type": features.task_type,
        "complexity": features.complexity_label,
        "ambiguity": round(features.ambiguity, 3),
        "is_multi_step": features.is_multi_step,
        "route": decision.target.value,
        "confidence": decision.confidence,
        "reasoning": decision.reasoning,
        "est_local_tokens": decision.estimated_local_tokens,
        "est_remote_tokens": decision.estimated_remote_tokens,
        "session_stats": stats,
    })


@app.route("/api/run", methods=["POST"])
def run_task():
    """Run a full task through the agent (classify + route + execute)."""
    data = request.get_json()
    prompt = data.get("prompt", "").strip()
    if not prompt:
        return jsonify({"error": "Missing prompt"}), 400

    api_key = os.getenv("FIREWORKS_API_KEY", "")
    if not api_key:
        return jsonify({
            "error": "No API key set",
            "message": "Set FIREWORKS_API_KEY environment variable to run live tasks. "
                       "Use /api/classify for classification-only (no API key needed)."
        }), 402

    loop = get_loop()
    agent = get_agent()

    try:
        future = asyncio.run_coroutine_threadsafe(
            agent.run(prompt), loop
        )
        resp: AgentResponse = future.result(timeout=120)

        return jsonify({
            "task_type": resp.routing_decision.task_id if resp.routing_decision else "unknown",
            "route": resp.route,
            "model": resp.model,
            "response": resp.text,
            "tokens_total": resp.tokens_total,
            "tokens_cost": resp.tokens_cost,
            "latency_ms": round(resp.latency_ms, 1),
            "cost_usd": resp.cost_usd,
            "confidence": resp.routing_decision.confidence if resp.routing_decision else 0,
            "reasoning": resp.routing_decision.reasoning if resp.routing_decision else "",
            "session_stats": agent.get_session_summary(),
        })

    except Exception as e:
        logger.error("Task failed: %s", e)
        return jsonify({"error": str(e)}), 500


@app.route("/api/stats")
def stats():
    """Return current session stats."""
    agent = get_agent()
    return jsonify(agent.get_session_summary())


@app.route("/api/reset", methods=["POST"])
def reset():
    """Reset the agent session."""
    global _agent, _router, _classifier
    _agent = TokenWiseAgent()
    _router = RoutingEngine()
    _classifier = TaskClassifier()
    return jsonify({"status": "reset"})


# ── Frontend ──

@app.route("/")
def index():
    return HTML_PAGE


# ────────────────────────────────────────────────────────────────
# Inline HTML/CSS/JS — clean, modern single-page app
# ────────────────────────────────────────────────────────────────

HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>TokenWise — Hybrid Token-Efficient Routing Agent</title>
<style>
  :root {
    --bg: #0f1117;
    --bg-card: #1a1d28;
    --bg-input: #242736;
    --border: #2d3148;
    --text: #e4e7ed;
    --text-dim: #8b90a0;
    --accent: #6366f1;
    --accent-glow: #818cf8;
    --local: #22c55e;
    --remote: #f59e0b;
    --cache: #3b82f6;
    --fallback: #ef4444;
    --radius: 10px;
    --shadow: 0 2px 12px rgba(0,0,0,0.3);
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', system-ui, sans-serif;
    background: var(--bg);
    color: var(--text);
    min-height: 100vh;
    line-height: 1.6;
  }
  .container { max-width: 1200px; margin: 0 auto; padding: 20px 24px; }

  /* Header */
  header {
    text-align: center;
    padding: 48px 24px 32px;
    border-bottom: 1px solid var(--border);
    margin-bottom: 32px;
  }
  header h1 {
    font-size: 2.2rem;
    font-weight: 700;
    background: linear-gradient(135deg, var(--accent-glow), var(--accent));
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    margin-bottom: 8px;
  }
  header .subtitle {
    color: var(--text-dim);
    font-size: 1rem;
  }
  .badge-row {
    display: flex;
    justify-content: center;
    gap: 12px;
    margin-top: 16px;
    flex-wrap: wrap;
  }
  .badge {
    padding: 4px 14px;
    border-radius: 20px;
    font-size: 0.8rem;
    font-weight: 600;
    letter-spacing: 0.3px;
  }
  .badge-local { background: rgba(34,197,94,0.15); color: var(--local); }
  .badge-remote { background: rgba(245,158,11,0.15); color: var(--remote); }
  .badge-deepseek { background: rgba(99,102,241,0.15); color: var(--accent-glow); }

  /* Layout */
  .main-layout {
    display: grid;
    grid-template-columns: 1fr 340px;
    gap: 24px;
    align-items: start;
  }
  @media (max-width: 860px) {
    .main-layout { grid-template-columns: 1fr; }
  }

  /* Cards */
  .card {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 20px;
    margin-bottom: 16px;
    box-shadow: var(--shadow);
    transition: border-color 0.2s;
  }
  .card:hover { border-color: var(--accent); }
  .card-header {
    font-size: 0.85rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.5px;
    color: var(--text-dim);
    margin-bottom: 12px;
    display: flex;
    align-items: center;
    gap: 8px;
  }

  /* Input */
  #promptInput {
    width: 100%;
    min-height: 120px;
    background: var(--bg-input);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    color: var(--text);
    font-family: inherit;
    font-size: 0.95rem;
    padding: 14px 16px;
    resize: vertical;
    line-height: 1.5;
  }
  #promptInput:focus {
    outline: none;
    border-color: var(--accent);
    box-shadow: 0 0 0 3px rgba(99,102,241,0.15);
  }
  #promptInput::placeholder { color: var(--text-dim); }

  .btn-row { display: flex; gap: 10px; margin-top: 12px; flex-wrap: wrap; }
  button {
    padding: 10px 22px;
    border: none;
    border-radius: 8px;
    font-weight: 600;
    font-size: 0.9rem;
    cursor: pointer;
    transition: all 0.2s;
    font-family: inherit;
  }
  .btn-primary {
    background: var(--accent);
    color: white;
  }
  .btn-primary:hover { background: var(--accent-glow); transform: translateY(-1px); }
  .btn-primary:disabled { opacity: 0.5; cursor: not-allowed; transform: none; }
  .btn-secondary {
    background: var(--bg-input);
    color: var(--text);
    border: 1px solid var(--border);
  }
  .btn-secondary:hover { border-color: var(--accent); }
  .btn-classify {
    background: transparent;
    color: var(--accent-glow);
    border: 1px solid var(--accent);
  }
  .btn-classify:hover { background: rgba(99,102,241,0.1); }

  /* Route indicator */
  .route-badge {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 6px 16px;
    border-radius: 22px;
    font-weight: 700;
    font-size: 0.85rem;
    text-transform: uppercase;
    letter-spacing: 0.5px;
  }
  .route-local { background: rgba(34,197,94,0.12); color: var(--local); }
  .route-remote { background: rgba(245,158,11,0.12); color: var(--remote); }
  .route-cache { background: rgba(59,130,246,0.12); color: var(--cache); }
  .route-fallback { background: rgba(239,68,68,0.12); color: var(--fallback); }

  /* Response */
  #responseArea {
    min-height: 80px;
    max-height: none;
    padding: 4px 0;
    white-space: pre-wrap;
    word-break: break-word;
    overflow-wrap: break-word;
    font-size: 0.95rem;
    line-height: 1.7;
    overflow-y: visible;
  }
  .response-meta {
    display: flex;
    gap: 20px;
    flex-wrap: wrap;
    padding: 12px 0 0;
    border-top: 1px solid var(--border);
    margin-top: 8px;
    color: var(--text-dim);
    font-size: 0.82rem;
  }
  .response-meta span {
    display: flex;
    align-items: center;
    gap: 4px;
  }
  .meta-value { color: var(--text); font-weight: 600; }

  /* Side panel */
  .stat-item {
    display: flex;
    justify-content: space-between;
    padding: 8px 0;
    border-bottom: 1px solid rgba(255,255,255,0.04);
    font-size: 0.88rem;
  }
  .stat-label { color: var(--text-dim); }
  .stat-value { font-weight: 600; font-variant-numeric: tabular-nums; }
  .stat-value.big { font-size: 1.6rem; color: var(--accent-glow); }

  /* Task type tag */
  .task-type-tag {
    display: inline-flex;
    align-items: center;
    gap: 4px;
    padding: 2px 10px;
    border-radius: 12px;
    font-size: 0.75rem;
    font-weight: 600;
    background: rgba(99,102,241,0.1);
    color: var(--accent-glow);
    margin-bottom: 6px;
  }

  /* Sample task cards */
  .sample-grid {
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(280px, 1fr));
    gap: 12px;
    margin-top: 16px;
  }
  .sample-card {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 14px 16px;
    cursor: pointer;
    transition: all 0.2s;
    display: flex;
    flex-direction: column;
    gap: 8px;
  }
  .sample-card:hover {
    border-color: var(--accent);
    transform: translateY(-2px);
    box-shadow: 0 4px 20px rgba(99,102,241,0.12);
  }
  .sample-card .sample-id {
    font-size: 0.75rem;
    font-weight: 700;
    color: var(--accent-glow);
  }
  .sample-card .sample-prompt {
    font-size: 0.85rem;
    line-height: 1.4;
    color: var(--text);
    display: -webkit-box;
    -webkit-line-clamp: 3;
    -webkit-box-orient: vertical;
    overflow: hidden;
  }
  .sample-card .sample-type {
    font-size: 0.72rem;
    color: var(--text-dim);
    text-transform: capitalize;
  }

  /* Spinner */
  .spinner {
    width: 18px; height: 18px;
    border: 2.5px solid var(--border);
    border-top: 2.5px solid var(--accent);
    border-radius: 50%;
    animation: spin 0.7s linear infinite;
    display: inline-block;
  }
  @keyframes spin { to { transform: rotate(360deg); } }

  /* Loading state */
  .loading-overlay {
    display: flex;
    align-items: center;
    gap: 10px;
    color: var(--text-dim);
    padding: 12px 0;
  }
  .hidden { display: none !important; }

  /* Tabs */
  .tab-row {
    display: flex;
    gap: 0;
    border-bottom: 1px solid var(--border);
    margin-bottom: 16px;
  }
  .tab {
    padding: 10px 20px;
    cursor: pointer;
    color: var(--text-dim);
    font-weight: 600;
    font-size: 0.9rem;
    border-bottom: 2px solid transparent;
    transition: all 0.2s;
  }
  .tab.active { color: var(--accent-glow); border-bottom-color: var(--accent); }
  .tab:hover { color: var(--text); }

  /* Error state */
  .error-box {
    background: rgba(239,68,68,0.08);
    border: 1px solid rgba(239,68,68,0.3);
    border-radius: 8px;
    padding: 12px 16px;
    color: #fca5a5;
    font-size: 0.88rem;
  }
  .success-box {
    background: rgba(34,197,94,0.08);
    border: 1px solid rgba(34,197,94,0.3);
    border-radius: 8px;
    padding: 12px 16px;
    color: #86efac;
    font-size: 0.88rem;
  }

  /* Reasoning */
  .reasoning p {
    margin-bottom: 4px;
    font-size: 0.85rem;
  }

  /* Section title */
  .section-title {
    font-size: 1.1rem;
    font-weight: 700;
    margin: 24px 0 12px;
    color: var(--text);
  }

  /* Footer */
  footer {
    text-align: center;
    padding: 40px 24px;
    color: var(--text-dim);
    font-size: 0.8rem;
    border-top: 1px solid var(--border);
    margin-top: 48px;
  }
</style>
</head>
<body>
<header>
  <h1>TokenWise</h1>
  <p class="subtitle">Hybrid Token-Efficient Routing Agent &middot; AMD Hackathon ACT II Track 1</p>
  <div class="badge-row">
    <span class="badge badge-local">Zero-Token Local</span>
    <span class="badge badge-remote">Smart Remote Routing</span>
    <span class="badge badge-deepseek">DeepSeek V4 Pro</span>
  </div>
</header>

<div class="container">
  <div class="main-layout">
    <!-- Left: Interactive Area -->
    <div>
      <!-- Tabs -->
      <div class="tab-row">
        <span class="tab active" data-tab="freeform">Free Input</span>
        <span class="tab" data-tab="samples">Sample Tasks</span>
      </div>

      <!-- Free Input Tab -->
      <div id="tab-freeform">
        <div class="card">
          <div class="card-header">Enter Your Task</div>
          <textarea id="promptInput"
            placeholder="Type or paste a task here...&#10;&#10;e.g. Explain quantum computing in simple terms.&#10;e.g. Write a Python function to merge two sorted arrays.&#10;e.g. Summarize the following article in one paragraph:"></textarea>
          <div class="btn-row">
            <button class="btn-classify" onclick="classifyTask()" id="classifyBtn">
              Analyze & Classify
            </button>
            <button class="btn-primary" onclick="runTask()" id="runBtn">
              Run Task
            </button>
            <button class="btn-secondary" onclick="resetSession()" id="resetBtn">
              Reset Session
            </button>
          </div>
        </div>

        <!-- Classification result -->
        <div id="classifyResult" class="card hidden"></div>

        <!-- Response -->
        <div id="responseCard" class="card hidden">
          <div class="card-header" id="responseHeader">Response</div>
          <div id="responseArea"></div>
          <div class="response-meta" id="responseMeta"></div>
        </div>
      </div>

      <!-- Sample Tasks Tab -->
      <div id="tab-samples" class="hidden">
        <p class="section-title">AMD Hackathon Track 1 — Official Sample Tasks</p>
        <p style="color: var(--text-dim); font-size: 0.88rem; margin-bottom: 8px;">
          Click any card to load it, then Analyze or Run.
        </p>
        <div class="sample-grid" id="sampleGrid"></div>
      </div>
    </div>

    <!-- Right: Dashboard -->
    <div>
      <div class="card">
        <div class="card-header">Session Dashboard</div>
        <div class="stat-item">
          <span class="stat-label">Tasks Processed</span>
          <span class="stat-value big" id="statTotal">0</span>
        </div>
        <div class="stat-item">
          <span class="stat-label">Local Calls (0 tokens)</span>
          <span class="stat-value" id="statLocal" style="color: var(--local)">0</span>
        </div>
        <div class="stat-item">
          <span class="stat-label">Remote Calls</span>
          <span class="stat-value" id="statRemote" style="color: var(--remote)">0</span>
        </div>
        <div class="stat-item">
          <span class="stat-label">Cache Hits</span>
          <span class="stat-value" id="statCache" style="color: var(--cache)">0</span>
        </div>
        <div class="stat-item">
          <span class="stat-label">Scored Tokens</span>
          <span class="stat-value" id="statTokens">0</span>
        </div>
        <div class="stat-item">
          <span class="stat-label">Local Tokens (Free)</span>
          <span class="stat-value" id="statLocalTokens" style="color: var(--local)">0</span>
        </div>
        <div class="stat-item">
          <span class="stat-label">API Cost</span>
          <span class="stat-value" id="statCost">$0.00</span>
        </div>
        <div class="stat-item">
          <span class="stat-label">Savings Rate</span>
          <span class="stat-value" id="statSavings" style="color: var(--local)">0%</span>
        </div>
        <div class="stat-item">
          <span class="stat-label">Avg Latency</span>
          <span class="stat-value" id="statLatency">0ms</span>
        </div>
      </div>

      <div class="card">
        <div class="card-header">Model Info</div>
        <div class="stat-item">
          <span class="stat-label">Remote Model</span>
          <span class="stat-value" id="modelName" style="font-size:0.8rem">Loading...</span>
        </div>
        <div class="stat-item">
          <span class="stat-label">Local Model</span>
          <span class="stat-value" id="localModel" style="font-size:0.8rem">Qwen2.5-7B (vLLM)</span>
        </div>
        <div class="stat-item">
          <span class="stat-label">Router Threshold</span>
          <span class="stat-value" style="font-size:0.8rem">0.65</span>
        </div>
      </div>
    </div>
  </div>
</div>

<footer>
  TokenWise &middot; Built for AMD MI300X GPUs &middot; Fireworks AI + DeepSeek V4 Pro
</footer>

<script>
// ── State ──
let currentPrompt = "";
let sampleTasks = [];

// ── Init ──
document.addEventListener("DOMContentLoaded", () => {
  // Tabs
  document.querySelectorAll(".tab").forEach(tab => {
    tab.addEventListener("click", () => {
      document.querySelectorAll(".tab").forEach(t => t.classList.remove("active"));
      tab.classList.add("active");
      const target = tab.dataset.tab;
      document.getElementById("tab-freeform").classList.toggle("hidden", target !== "freeform");
      document.getElementById("tab-samples").classList.toggle("hidden", target !== "samples");
    });
  });

  // Load sample tasks
  fetch("/api/samples")
    .then(r => r.json())
    .then(tasks => {
      sampleTasks = tasks;
      renderSamples(tasks);
    });

  // Load model info
  fetch("/api/health")
    .then(r => r.json())
    .then(d => {
      document.getElementById("modelName").textContent = d.model || "unknown";
    })
    .catch(() => {
      document.getElementById("modelName").textContent = "API not available";
    });

  // Enter key in textarea runs classify
  document.getElementById("promptInput").addEventListener("keydown", (e) => {
    if (e.key === "Enter" && e.ctrlKey) {
      e.preventDefault();
      runTask();
    }
  });
});

// ── Render sample task cards ──
function renderSamples(tasks) {
  const grid = document.getElementById("sampleGrid");
  grid.innerHTML = tasks.map(t => `
    <div class="sample-card" onclick="selectSample('${t.id}')" data-id="${t.id}">
      <span class="sample-id">${t.id}</span>
      <span class="sample-type">${t.type.replace(/_/g, " ")}</span>
      <p class="sample-prompt">${escapeHtml(t.prompt)}</p>
    </div>
  `).join("");
}

// ── Select a sample task ──
function selectSample(id) {
  const task = sampleTasks.find(t => t.id === id);
  if (!task) return;

  // Switch to freeform tab
  document.querySelectorAll(".tab").forEach(t => t.classList.remove("active"));
  document.querySelector("[data-tab=freeform]").classList.add("active");
  document.getElementById("tab-freeform").classList.remove("hidden");
  document.getElementById("tab-samples").classList.add("hidden");

  // Set prompt
  document.getElementById("promptInput").value = task.prompt;
  currentPrompt = task.prompt;

  // Highlight the selected card
  document.querySelectorAll(".sample-card").forEach(c => {
    c.style.borderColor = c.dataset.id === id ? "var(--accent)" : "var(--border)";
  });

  // Auto-classify
  classifyTask();
}

// ── Classify ──
async function classifyTask() {
  const prompt = document.getElementById("promptInput").value.trim();
  if (!prompt) return;

  const btn = document.getElementById("classifyBtn");
  const resultCard = document.getElementById("classifyResult");

  btn.disabled = true;
  btn.innerHTML = '<span class="spinner"></span> Analyzing...';
  resultCard.classList.remove("hidden");
  resultCard.innerHTML = '<div class="loading-overlay"><span class="spinner"></span> Analyzing task complexity...</div>';

  try {
    const resp = await fetch("/api/classify", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ prompt }),
    });

    if (resp.status === 402) {
      resultCard.innerHTML = `
        <div class="error-box">
          <strong>No API Key</strong><br>
          Set <code>FIREWORKS_API_KEY</code> in your environment to run tasks.<br>
          Classification shows routing decisions without API calls.
        </div>`;
      btn.disabled = false;
      btn.innerHTML = "Analyze &amp; Classify";
      return;
    }

    const data = await resp.json();

    let routeClass = data.route === "local" ? "route-local" : "route-remote";
    resultCard.innerHTML = `
      <div class="card-header">Classification Result</div>
      <div style="display: flex; align-items: center; gap: 12px; flex-wrap: wrap; margin-bottom: 12px;">
        <span class="task-type-tag">${data.task_type || "unknown"}</span>
        <span style="color: var(--text-dim); font-size: 0.85rem;">Complexity: <strong>${data.complexity || "?"}</strong></span>
        <span class="route-badge ${routeClass}">${data.route.toUpperCase()}</span>
        <span style="font-size: 0.85rem; color: var(--text-dim);">Confidence: <strong>${(data.confidence * 100).toFixed(0)}%</strong></span>
      </div>
      <div class="reasoning" style="color: var(--text-dim); font-size: 0.85rem;">
        <p>Reasoning: ${escapeHtml(data.reasoning || "")}</p>
        <p>Est. tokens: local=${data.est_local_tokens || "?"}, remote=${data.est_remote_tokens || "?"}</p>
        ${data.is_multi_step ? '<p>Multi-step task detected</p>' : ''}
      </div>
    `;
  } catch (e) {
    resultCard.innerHTML = `<div class="error-box">Classification failed: ${escapeHtml(e.message)}</div>`;
  } finally {
    btn.disabled = false;
    btn.innerHTML = "Analyze &amp; Classify";
  }
}

// ── Run task ──
async function runTask() {
  const prompt = document.getElementById("promptInput").value.trim();
  if (!prompt) {
    alert("Please enter a task first.");
    return;
  }
  currentPrompt = prompt;

  const runBtn = document.getElementById("runBtn");
  const classifyBtn = document.getElementById("classifyBtn");
  const responseCard = document.getElementById("responseCard");
  const responseArea = document.getElementById("responseArea");
  const responseMeta = document.getElementById("responseMeta");
  const responseHeader = document.getElementById("responseHeader");
  const classifyResult = document.getElementById("classifyResult");

  runBtn.disabled = true;
  classifyBtn.disabled = true;
  runBtn.innerHTML = '<span class="spinner"></span> Running...';

  responseCard.classList.remove("hidden");
  responseArea.innerHTML = '<div class="loading-overlay"><span class="spinner"></span> Processing task through the routing agent...</div>';
  responseMeta.innerHTML = "";

  try {
    const resp = await fetch("/api/run", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ prompt }),
    });

    const data = await resp.json();

    if (resp.status === 402 || data.error === "No API key set") {
      responseArea.innerHTML = `
        <div class="error-box">
          <strong>API Key Required</strong><br>
          ${data.message || "Set FIREWORKS_API_KEY to run live tasks."}<br><br>
          <strong>Try the Analyze button</strong> to see how the router classifies this task (no API key needed).
        </div>`;
      responseCard.classList.remove("hidden");
      runBtn.disabled = false;
      classifyBtn.disabled = false;
      runBtn.innerHTML = "Run Task";
      classifyBtn.innerHTML = "Analyze &amp; Classify";
      return;
    }

    if (!resp.ok) {
      throw new Error(data.error || `HTTP ${resp.status}`);
    }

    // Route badge
    let routeClass = "route-remote";
    if (data.route === "local") routeClass = "route-local";
    else if (data.route === "cache") routeClass = "route-cache";
    else if (data.route === "remote_fallback") routeClass = "route-fallback";

    responseHeader.innerHTML = `
      Response
      <span class="route-badge ${routeClass}" style="margin-left: 12px;">
        ${data.route.toUpperCase()}
      </span>
      <span class="task-type-tag" style="margin-left: 8px;">${data.task_type || "?"}</span>
    `;

    responseArea.textContent = data.response || "(empty response)";
    responseMeta.innerHTML = `
      <span>Model: <strong class="meta-value">${data.model || "?"}</strong></span>
      <span>Tokens: <strong class="meta-value">${data.tokens_total?.toLocaleString() || 0}</strong></span>
      <span>Scored: <strong class="meta-value" style="color: var(--remote)">${data.tokens_cost?.toLocaleString() || 0}</strong></span>
      <span>Latency: <strong class="meta-value">${data.latency_ms || 0}ms</strong></span>
      <span>Cost: <strong class="meta-value" style="color: var(--remote)">$${(data.cost_usd || 0).toFixed(6)}</strong></span>
    `;

    // Update classification result too
    if (classifyResult) {
      let rClass = data.route === "local" ? "route-local" : "route-remote";
      classifyResult.classList.remove("hidden");
      classifyResult.innerHTML = `
        <div class="card-header">Routing Decision</div>
        <div style="display: flex; align-items: center; gap: 12px; flex-wrap: wrap;">
          <span class="route-badge ${rClass}">${data.route.toUpperCase()}</span>
          <span style="color: var(--text-dim); font-size: 0.85rem;">
            Confidence: <strong>${(data.confidence * 100).toFixed(0)}%</strong>
          </span>
        </div>
        <p style="color: var(--text-dim); font-size: 0.83rem; margin-top: 8px;">
          ${escapeHtml(data.reasoning || "")}
        </p>
      `;
    }

    // Update stats
    updateStats(data.session_stats);

  } catch (e) {
    responseArea.innerHTML = `<div class="error-box">Error: ${escapeHtml(e.message)}</div>`;
    responseCard.classList.remove("hidden");
  } finally {
    runBtn.disabled = false;
    classifyBtn.disabled = false;
    runBtn.innerHTML = "Run Task";
    classifyBtn.innerHTML = "Analyze &amp; Classify";
  }
}

// ── Update stats dashboard ──
function updateStats(s) {
  if (!s) return;
  document.getElementById("statTotal").textContent = s.total_tasks || 0;
  document.getElementById("statLocal").textContent = s.local_calls || 0;
  document.getElementById("statRemote").textContent = s.remote_calls || 0;
  document.getElementById("statCache").textContent = s.cache_hits || 0;
  document.getElementById("statTokens").textContent = (s.total_scored_tokens || 0).toLocaleString();
  document.getElementById("statLocalTokens").textContent = (s.total_local_tokens || 0).toLocaleString();
  document.getElementById("statCost").textContent = "$" + (s.total_cost_usd || 0).toFixed(4);
  document.getElementById("statSavings").textContent = ((s.savings_rate || 0) * 100).toFixed(0) + "%";
  document.getElementById("statLatency").textContent = (s.avg_latency_ms || 0) + "ms";
}

// ── Reset session ──
async function resetSession() {
  await fetch("/api/reset", { method: "POST" });

  document.getElementById("responseCard").classList.add("hidden");
  document.getElementById("classifyResult").classList.add("hidden");
  document.getElementById("promptInput").value = "";

  document.getElementById("statTotal").textContent = "0";
  document.getElementById("statLocal").textContent = "0";
  document.getElementById("statRemote").textContent = "0";
  document.getElementById("statCache").textContent = "0";
  document.getElementById("statTokens").textContent = "0";
  document.getElementById("statLocalTokens").textContent = "0";
  document.getElementById("statCost").textContent = "$0.0000";
  document.getElementById("statSavings").textContent = "0%";
  document.getElementById("statLatency").textContent = "0ms";
}

// ── Helpers ──
function escapeHtml(s) {
  const d = document.createElement("div");
  d.textContent = s;
  return d.innerHTML;
}
</script>
</body>
</html>"""


# ────────────────────────────────────────────────────────────────
# Entry point
# ────────────────────────────────────────────────────────────────

def run(port: int = 8080, host: str = "0.0.0.0", debug: bool = False):
    """Start the web demo server (importable)."""
    print("=" * 60)
    print("  TokenWise Web Demo")
    print(f"  http://0.0.0.0:{port}")
    print(f"  Model: {_config.remote.model_name}")
    api_key = os.getenv("FIREWORKS_API_KEY", "")
    if api_key:
        print(f"  API key: {api_key[:12]}... (loaded)")
    else:
        print("  API key: NOT SET — classify only, run needs API key")
    print("=" * 60)
    app.run(host=host, port=port, debug=debug)


def main():
    import argparse
    parser = argparse.ArgumentParser(description="TokenWise Web Demo")
    parser.add_argument("--port", "-p", type=int, default=8080,
                        help="Port to listen on")
    parser.add_argument("--host", default="0.0.0.0",
                        help="Host to bind to (0.0.0.0 = accessible from anywhere)")
    parser.add_argument("--debug", action="store_true",
                        help="Enable Flask debug mode")
    args = parser.parse_args()
    run(port=args.port, host=args.host, debug=args.debug)


if __name__ == "__main__":
    main()
