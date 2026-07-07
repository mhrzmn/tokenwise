"""
TokenWise Configuration
Central settings for the Hybrid Token-Efficient Routing Agent.
"""

import os
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent


@dataclass
class LocalModelConfig:
    """Local vLLM model serving on AMD MI300X GPU."""

    # vLLM server
    host: str = os.getenv("VLLM_HOST", "127.0.0.1")
    port: int = int(os.getenv("VLLM_PORT", "8000"))
    model_name: str = os.getenv("LOCAL_MODEL", "Qwen/Qwen2.5-7B-Instruct")

    # GPU settings
    gpu_memory_utilization: float = float(
        os.getenv("GPU_MEM_UTIL", "0.90")
    )
    tensor_parallel_size: int = int(os.getenv("TENSOR_PARALLEL", "1"))
    max_model_len: Optional[int] = int(os.getenv("MAX_MODEL_LEN", "8192"))
    dtype: str = os.getenv("DTYPE", "auto")
    quantization: Optional[str] = os.getenv("QUANTIZATION", None)

    # Generation defaults
    max_tokens: int = 1024
    temperature: float = 0.0
    top_p: float = 1.0

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}/v1"


@dataclass
class RemoteModelConfig:
    """Fireworks AI remote model configuration."""

    api_key: str = os.getenv(
        "FIREWORKS_API_KEY", ""
    )
    base_url: str = "https://api.fireworks.ai/inference/v1"
    model_name: str = os.getenv(
        "REMOTE_MODEL", "accounts/fireworks/models/llama-v3p1-70b-instruct"
    )
    max_tokens: int = 4096
    temperature: float = 0.0
    top_p: float = 1.0

    # Cost estimation (per 1M tokens)
    input_cost_per_mtok: float = float(
        os.getenv("REMOTE_INPUT_COST", "0.90")
    )
    output_cost_per_mtok: float = float(
        os.getenv("REMOTE_OUTPUT_COST", "0.90")
    )


@dataclass
class CacheConfig:
    """Semantic cache configuration."""

    enabled: bool = True
    backend: str = "disk"  # disk | redis | memory
    cache_dir: str = str(PROJECT_ROOT / "cache" / "responses")
    similarity_threshold: float = 0.92
    max_cache_entries: int = 10000
    ttl_seconds: int = 3600  # 1 hour


@dataclass
class RouterConfig:
    """Routing engine configuration."""

    # Confidence thresholds for routing decisions
    local_confidence_threshold: float = float(
        os.getenv("ROUTER_LOCAL_THRESHOLD", "0.65")
    )
    remote_confidence_threshold: float = float(
        os.getenv("ROUTER_REMOTE_THRESHOLD", "0.35")
    )

    # Embedding model for task classification (tiny, runs on CPU)
    embedding_model: str = os.getenv(
        "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
    )

    # Router decision weights
    complexity_weight: float = 0.40
    confidence_weight: float = 0.35
    token_budget_weight: float = 0.25

    # Fallback strategy
    max_local_attempts: int = 1
    fallback_to_remote: bool = True

    # Token budget for evaluation (0 = unlimited)
    default_token_budget: int = int(
        os.getenv("TOKEN_BUDGET", "0")
    )


@dataclass
class AppConfig:
    """Top-level application configuration."""

    local: LocalModelConfig = field(default_factory=LocalModelConfig)
    remote: RemoteModelConfig = field(default_factory=RemoteModelConfig)
    cache: CacheConfig = field(default_factory=CacheConfig)
    router: RouterConfig = field(default_factory=RouterConfig)

    # Task registry
    task_definitions_path: str = str(
        PROJECT_ROOT / "tasks" / "definitions.yaml"
    )

    # Logging
    log_level: str = os.getenv("LOG_LEVEL", "INFO")

    # Demo
    demo_port: int = int(os.getenv("DEMO_PORT", "7860"))
    demo_share: bool = os.getenv("DEMO_SHARE", "false").lower() == "true"


# Singleton
_config: Optional[AppConfig] = None


def get_config() -> AppConfig:
    global _config
    if _config is None:
        _config = AppConfig()
    return _config
