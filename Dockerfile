# TokenWise — Hybrid Token-Efficient Routing Agent
# AMD Developer Hackathon: ACT II — Track 1
# Requires: ROCm, AMD MI300X GPU

# --- Stage 1: Base ROCm image ---
FROM rocm/vllm:latest AS base

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV VLLM_HOST=0.0.0.0
ENV VLLM_PORT=8000

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3-pip git curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# --- Stage 2: Python dependencies ---
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# --- Stage 3: Application code ---
COPY . .

# Install the tokenwise package
RUN pip install --no-cache-dir -e .

# Create cache directory
RUN mkdir -p /app/cache/responses

# --- Stage 4: Runtime ---
EXPOSE 8080 8000 7860

# Default: launch clean web demo (no Gradio needed)
CMD ["python", "demo/web_demo.py", "--port", "8080", "--host", "0.0.0.0"]
