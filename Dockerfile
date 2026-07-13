# TokenWise — Hybrid Token-Efficient Routing Agent
# AMD Developer Hackathon: ACT II — Track 1
#
# Build:  docker build -t tokenwise .
# Run:    docker run --device /dev/kfd --device /dev/dri -e FIREWORKS_API_KEY -p 8080:8080 tokenwise

FROM rocm/vllm:latest

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV VLLM_HOST=0.0.0.0
ENV VLLM_PORT=8000
ENV WEB_PORT=8080

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3-pip git curl wget \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .
RUN pip install --no-cache-dir -e .
RUN mkdir -p /app/cache/responses

EXPOSE 8080 8000

# Single command: start vLLM + wait + start web demo
CMD ["bash", "-c", "\
  python -m vllm.entrypoints.openai.api_server \
    --model Qwen/Qwen2.5-7B-Instruct \
    --host 0.0.0.0 --port 8000 \
    --gpu-memory-utilization 0.90 --dtype auto --max-model-len 8192 & \
  for i in $(seq 1 150); do \
    curl -s http://127.0.0.1:8000/health && break; \
    sleep 2; \
  done; \
  python demo/web_demo.py --port 8080 --host 0.0.0.0"]
