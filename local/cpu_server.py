"""
CPU-based local model server — OpenAI-compatible API.
Runs a small instruct model on CPU when no GPU is available.
Uses the same /v1/chat/completions and /health endpoints as vLLM.

Usage:
    python local/cpu_server.py --model Qwen/Qwen2.5-0.5B-Instruct --port 8000

First run downloads ~1GB model from HuggingFace. Subsequent runs load from cache.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time
import uuid
from pathlib import Path

# Allow running from project root
_PKG = Path(__file__).resolve().parent.parent
if str(_PKG.parent) not in sys.path:
    sys.path.insert(0, str(_PKG.parent))

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("cpu-server")

_MODEL = None
_TOKENIZER = None
_MODEL_NAME = ""


def load_model(model_name: str = "Qwen/Qwen2.5-0.5B-Instruct"):
    """Lazy-load the model on first request."""
    global _MODEL, _TOKENIZER, _MODEL_NAME

    if _MODEL is not None and _MODEL_NAME == model_name:
        return

    logger.info("Loading model %s on CPU (this may take 1-2 minutes first time)...", model_name)
    t0 = time.time()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    _TOKENIZER = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    _MODEL = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float32,
        device_map="cpu",
        trust_remote_code=True,
        low_cpu_mem_usage=True,
    )
    _MODEL.eval()
    _MODEL_NAME = model_name

    elapsed = time.time() - t0
    logger.info("Model loaded in %.1f seconds on CPU", elapsed)


def generate_response(messages: list[dict], max_tokens: int = 256, temperature: float = 0.0) -> tuple[str, int, int]:
    """Generate a response using the CPU model. Returns (text, prompt_tokens, completion_tokens)."""
    import torch

    # Apply chat template
    if hasattr(_TOKENIZER, "apply_chat_template"):
        input_text = _TOKENIZER.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
    else:
        # Fallback: concatenate messages
        input_text = "\n".join(
            f"{'User' if m['role'] == 'user' else 'Assistant'}: {m['content']}"
            for m in messages
        )

    inputs = _TOKENIZER(input_text, return_tensors="pt")
    prompt_tokens = inputs.input_ids.shape[1]

    with torch.no_grad():
        outputs = _MODEL.generate(
            inputs.input_ids,
            max_new_tokens=max_tokens,
            temperature=temperature if temperature > 0 else None,
            do_sample=temperature > 0,
            pad_token_id=_TOKENIZER.pad_token_id or _TOKENIZER.eos_token_id,
            eos_token_id=_TOKENIZER.eos_token_id,
        )

    # Decode only the new tokens
    completion_ids = outputs[0][prompt_tokens:]
    completion_tokens = len(completion_ids)
    text = _TOKENIZER.decode(completion_ids, skip_special_tokens=True)

    return text, prompt_tokens, completion_tokens


# ── Flask server ─────────────────────────────────────────────
def create_app():
    from flask import Flask, request, jsonify

    app = Flask(__name__)

    @app.route("/health")
    def health():
        return jsonify({"status": "ok", "model": _MODEL_NAME or "loading"})

    @app.route("/v1/chat/completions", methods=["POST"])
    def chat_completions():
        data = request.get_json()
        if not data:
            return jsonify({"error": "No JSON body"}), 400

        messages = data.get("messages", [])
        if not messages:
            return jsonify({"error": "No messages"}), 400

        max_tokens = data.get("max_tokens", 256)
        temperature = data.get("temperature", 0.0)

        # Ensure model is loaded
        model_name = data.get("model", _MODEL_NAME or "Qwen/Qwen2.5-0.5B-Instruct")
        try:
            load_model(model_name)
        except Exception as e:
            logger.error("Model load failed: %s", e)
            return jsonify({
                "error": {"message": f"Model failed to load: {e}", "type": "server_error"}
            }), 500

        try:
            text, prompt_tokens, completion_tokens = generate_response(
                messages, max_tokens=max_tokens, temperature=temperature
            )
        except Exception as e:
            logger.error("Generation failed: %s", e)
            return jsonify({
                "error": {"message": f"Generation failed: {e}", "type": "server_error"}
            }), 500

        return jsonify({
            "id": f"chatcmpl-{uuid.uuid4().hex[:24]}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": _MODEL_NAME,
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "finish_reason": "stop",
            }],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
        })

    @app.route("/v1/models")
    def models():
        return jsonify({
            "object": "list",
            "data": [{
                "id": _MODEL_NAME or "local-cpu-model",
                "object": "model",
                "created": int(time.time()),
                "owned_by": "tokenwise",
            }],
        })

    return app


# ── Entry point ──────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="TokenWise CPU Model Server")
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct",
                        help="Model to load (default: Qwen2.5-0.5B-Instruct, ~1GB)")
    parser.add_argument("--port", type=int, default=8000,
                        help="Port to listen on")
    parser.add_argument("--host", default="0.0.0.0",
                        help="Host to bind to")
    args = parser.parse_args()

    os.environ["LOCAL_MODEL"] = args.model
    global _MODEL_NAME
    _MODEL_NAME = args.model

    print("=" * 50)
    print(f"  TokenWise CPU Model Server")
    print(f"  Model: {args.model}")
    print(f"  http://{args.host}:{args.port}")
    print("=" * 50)

    app = create_app()
    app.run(host=args.host, port=args.port, debug=False)


if __name__ == "__main__":
    main()
