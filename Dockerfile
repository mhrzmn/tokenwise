# TokenWise  Hybrid Token-Efficient Routing Agent
# AMD Developer Hackathon: ACT II  Track 1
# Requires: ROCm, vLLM, AMD MI300X GPU

# --- Stage 1: Base ROCm image ---
FROM rocm/vllm:latest AS base

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV VLLM_HOST=0.0.0.0
ENV VLLM_PORT=8000
ENV DEMO_PORT=7860

RUN apt-get update && apt-get install -y --no-install-recommends     python3-pip     git     curl     && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# --- Stage 2: Python dependencies ---
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# --- Stage 3: Application code ---
COPY . .

# Create cache directory
RUN mkdir -p /app/cache/responses

# --- Stage 4: Runtime ---
EXPOSE 7860 8000

# Default: launch Gradio demo
CMD ["python", "main.py", "demo", "--port", "7860"]
