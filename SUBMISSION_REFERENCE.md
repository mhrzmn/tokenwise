# TokenWise — Submission Reference Card

Use this to fill out the lablab.ai submission form.

───────────────────────────────────────────────────

## 📋 Project Title

TokenWise: Hybrid Token-Efficient Routing Agent

───────────────────────────────────────────────────

## 📝 Short Description

(1-2 sentences, ~200 chars max)

TokenWise is an intelligent routing agent that minimizes LLM token costs by dynamically deciding whether to process each task on a local AMD MI300X GPU (zero tokens) or escalate to a remote Fireworks AI model, using semantic embeddings and confidence scoring in real time.

───────────────────────────────────────────────────

## 📄 Long Description

(Full story of your project)

TokenWise is a hybrid token-efficient routing agent built for the AMD MI300X GPU and the ACT II Track 1 hackathon. It acts as smart middleware between user tasks and large language models, automatically deciding where each request should be processed to minimize token costs while maintaining response accuracy.

### The Problem
LLM API costs are exploding — every token sent to a cloud model costs money. For hackathon scoring, every Fireworks AI token counts against your score. But most everyday tasks (summarization, translation, classification, simple Q&A) don't need a 70B-parameter cloud model. Developers waste tokens routing everything to expensive remote APIs.

### The Solution
TokenWise solves this with a three-layer architecture:

1. **Semantic Task Classification** — An embedding model (all-MiniLM-L6-v2) analyzes each incoming task and classifies it into one of 14 task types (QA, summarization, translation, code generation, creative writing, etc.) while scoring its complexity.

2. **Confidence-Weighted Router** — A hybrid routing engine combines embedding similarity (40%), confidence scoring (35%), and token budget awareness (25%) to decide: local or remote. Tasks above a configurable threshold route to a local vLLM-served Qwen2.5-7B model on the AMD MI300X — ZERO tokens scored. Complex tasks below threshold escalate to Fireworks AI's remote API (Llama 3.1 70B).

3. **Self-Eval Accuracy Check** — After the local model responds, a post-response quality check verifies the answer is substantive, relevant, and task-appropriate. Responses flagged as low-quality (refusals, empty outputs, missing code in code tasks) automatically fall back to the remote model, ensuring accuracy never suffers.

4. **Semantic Cache** — An embedding-based response cache intercepts semantically similar queries, serving answers at zero tokens without touching any model at all.

### Built for AMD MI300X
- vLLM with ROCm 7.2.1 for optimized inference
- FlashAttention and tensor parallelism support
- Docker-ready with ROCm runtime
- Containerized: one docker compose up runs everything

### Key Results
- 16/16 tests passing
- Routing latency: ~10-30ms
- 14 task types in extensible YAML registry
- Real-time cost estimation for remote API calls
- Gradio demo with live routing visualization

───────────────────────────────────────────────────

## 🏷️ Technology and Category Tags

Primary tags (pick all that apply):
- AI Agent
- LLM Router
- Model Orchestration
- Token Optimization
- Hybrid Inference
- AMD ROCm
- vLLM
- Fireworks AI
- Python
- Gradio

Technologies used:
- AMD MI300X GPU
- ROCm 7.2.1
- vLLM
- Fireworks AI API
- Qwen2.5-7B-Instruct
- Llama 3.1 70B
- Sentence Transformers (all-MiniLM-L6-v2)
- Docker
- Python 3.10+
- Gradio 4.x
- Plotly

───────────────────────────────────────────────────

## 🔗 URLs

GitHub: https://github.com/mhrzmn/tokenwise
Demo: (your Gradio --share URL or deployed URL)
