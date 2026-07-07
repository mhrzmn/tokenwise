"""
vLLM server lifecycle manager for AMD MI300X GPU.
Handles startup, health checks, model loading, and shutdown.
"""
from __future__ import annotations

import json
import logging
import subprocess
import time
from pathlib import Path
from typing import Optional

import httpx

from ..config.settings import LocalModelConfig, get_config

logger = logging.getLogger(__name__)


class VLLMServerManager:
    """Manage vLLM server lifecycle on AMD MI300X with ROCm."""

    def __init__(self, config: Optional[LocalModelConfig] = None):
        self.config = config or get_config().local
        self._process: Optional[subprocess.Popen] = None

    def build_command(self) -> list[str]:
        """Build the vLLM serve command for AMD GPU."""
        cmd = [
            "python", "-m", "vllm.entrypoints.openai.api_server",
            "--model", self.config.model_name,
            "--host", self.config.host,
            "--port", str(self.config.port),
            "--gpu-memory-utilization", str(self.config.gpu_memory_utilization),
            "--tensor-parallel-size", str(self.config.tensor_parallel_size),
            "--dtype", self.config.dtype,
        ]
        if self.config.max_model_len:
            cmd.extend(["--max-model-len", str(self.config.max_model_len)])
        if self.config.quantization:
            cmd.extend(["--quantization", self.config.quantization])
        return cmd

    def start(self, background: bool = True) -> None:
        """Start the vLLM server."""
        cmd = self.build_command()
        logger.info("Starting vLLM server: %s", " ".join(cmd))

        if background:
            self._process = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            logger.info(
                "vLLM server starting in background (PID: %d)", self._process.pid
            )
        else:
            subprocess.run(cmd, check=True)

    def stop(self) -> None:
        """Stop the vLLM server gracefully."""
        if self._process and self._process.poll() is None:
            logger.info("Stopping vLLM server (PID: %d)", self._process.pid)
            self._process.terminate()
            try:
                self._process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self._process.kill()
                self._process.wait()

    async def wait_until_ready(
        self, timeout_seconds: int = 300, poll_interval: float = 2.0
    ) -> bool:
        """Poll the health endpoint until the server is ready."""
        deadline = time.monotonic() + timeout_seconds
        health_url = f"http://{self.config.host}:{self.config.port}/health"

        async with httpx.AsyncClient() as client:
            while time.monotonic() < deadline:
                try:
                    resp = await client.get(health_url, timeout=5.0)
                    if resp.status_code == 200:
                        logger.info("vLLM server is ready!")
                        return True
                except Exception:
                    pass
                logger.debug("Waiting for vLLM server...")
                await __import__("asyncio").sleep(poll_interval)

        logger.error("vLLM server did not become ready within %ds", timeout_seconds)
        return False

    async def get_model_info(self) -> dict:
        """Query vLLM for model information."""
        try:
            async with httpx.AsyncClient() as client:
                resp = await client.get(
                    f"http://{self.config.host}:{self.config.port}/v1/models",
                    timeout=10.0,
                )
                if resp.status_code == 200:
                    return resp.json()
        except Exception as e:
            logger.warning("Could not fetch model info: %s", e)
        return {}

    def is_running(self) -> bool:
        """Check if the managed process is still running."""
        return self._process is not None and self._process.poll() is None
