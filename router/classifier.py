"""
Task complexity classifier using lightweight embeddings.

Extracts features from task descriptions and classifies them
to inform the routing decision engine.
"""

from __future__ import annotations

import hashlib
import logging
import re
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)

# ── Known task-type definitions ──────────────────────────────────────
# These form the "clusters" we compare against for similarity scoring.

TASK_TEMPLATES: dict[str, list[str]] = {
    "summarization": [
        "summarize this text",
        "write a summary of the following",
        "give me a brief summary",
        "tl;dr of the article",
        "condense this document",
    ],
    "qa": [
        "answer the question based on the context",
        "what is the answer to",
        "read the passage and answer",
        "based on the text above, what is",
    ],
    "code_generation": [
        "write a python function that",
        "implement the following algorithm",
        "write code to solve",
        "fix the bug in this code",
        "debug this function",
        "create a React component",
    ],
    "classification": [
        "classify the sentiment",
        "what category does this belong to",
        "label the following text",
        "is this positive or negative",
    ],
    "translation": [
        "translate from English to",
        "translate the following text",
        "convert to Spanish",
    ],
    "extraction": [
        "extract all names from",
        "find the dates mentioned in",
        "pull out the key entities",
        "extract structured data from",
    ],
    "reasoning": [
        "explain why",
        "step by step reasoning",
        "think through this problem",
        "solve the logic puzzle",
        "prove that",
    ],
    "creative_writing": [
        "write a story about",
        "compose a poem",
        "write a blog post",
        "create a marketing copy",
    ],
    "math": [
        "calculate",
        "solve this equation",
        "what is the derivative of",
        "compute the integral",
        "mathematical proof",
    ],
    "chat": [
        "hello",
        "how are you",
        "tell me a joke",
        "what's your opinion",
    ],
}

# Complexity heuristics (regex-based, lightweight)
COMPLEXITY_PATTERNS: dict[str, list[str]] = {
    "high": [
        r"\b(prove|derive|optimize|design|architect)\b",
        r"\b(multi-step|step.*step|chain.*thought)\b",
        r"\b(implement\s+a\s+(system|pipeline|framework))\b",
        r"\b(debug|troubleshoot|refactor.*complex)\b",
    ],
    "medium": [
        r"\b(explain|describe|compare|contrast|analyze)\b",
        r"\b(write\s+(code|function|class))\b",
        r"\b(translate|summarize.*detailed)\b",
    ],
    "low": [
        r"\b(define|list|what\s+is|who\s+is|when\s+did)\b",
        r"\b(hello|hi|hey|thanks|bye)\b",
        r"\b(classify|label|categorize|tag)\b",
    ],
}


@dataclass
class TaskFeatures:
    """Extracted features from a task for routing decisions."""

    task_type: str = "general"
    input_length: int = 0
    complexity_label: str = "medium"  # low | medium | high
    ambiguity: float = 0.5  # 0..1, higher = more ambiguous
    is_multi_step: bool = False
    domain_known: bool = True
    similarity_to_known: float = 0.0
    embedding: Optional[np.ndarray] = None
    extra: dict = field(default_factory=dict)


class TaskClassifier:
    """
    Lightweight task classifier for routing decisions.

    Uses sentence-transformers embeddings (tiny model, ~80 MB)
    plus rule-based heuristics. Runs entirely on CPU — zero GPU cost.
    """

    def __init__(self, embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"):
        self._embedding_model_name = embedding_model
        self._model = None  # lazy-loaded
        self._template_embeddings: dict[str, np.ndarray] = {}
        self._initialized = False

    # ------------------------------------------------------------------
    # Public
    # ------------------------------------------------------------------

    def classify(self, task: str, task_type: str = "general") -> TaskFeatures:
        """Extract features from a task description."""
        if not self._initialized:
            self._lazy_init()

        # Rule-based features first (zero cost)
        detected_type = task_type if task_type != "general" else self._detect_type(task)
        complexity = self._detect_complexity(task)
        ambiguity = self._detect_ambiguity(task)
        multi_step = self._detect_multi_step(task)
        domain_known = self._domain_known(task)

        # Embedding-based similarity (if model loaded)
        similarity = self._compute_similarity(task, detected_type)

        return TaskFeatures(
            task_type=detected_type,
            input_length=len(task),
            complexity_label=complexity,
            ambiguity=ambiguity,
            is_multi_step=multi_step,
            domain_known=domain_known,
            similarity_to_known=similarity,
        )

    def encode(self, text: str) -> list[float] | None:
        """Encode text to an embedding vector.
        Uses sentence-transformers if available; returns None otherwise."""
        if not self._initialized:
            self._lazy_init()
        if self._model is None:
            return None
        try:
            import numpy as np
            emb = self._model.encode(text, convert_to_numpy=True)
            return emb.tolist()
        except Exception:
            return None

    # ------------------------------------------------------------------
    # Rule-based detection
    # ------------------------------------------------------------------

    def _detect_type(self, task: str) -> str:
        """Detect task type by keyword matching against templates."""
        task_lower = task.lower()
        scores: dict[str, int] = {}

        for ttype, templates in TASK_TEMPLATES.items():
            score = 0
            for tmpl in templates:
                # Count keyword overlap
                tmpl_words = set(tmpl.lower().split())
                task_words = set(task_lower.split())
                overlap = tmpl_words & task_words
                score += len(overlap)
            scores[ttype] = score

        if scores:
            best = max(scores, key=scores.get)
            if scores[best] > 0:
                return best
        return "general"

    def _detect_complexity(self, task: str) -> str:
        """Classify task complexity: low | medium | high."""
        task_lower = task.lower()

        # Check high-complexity patterns first
        for pattern in COMPLEXITY_PATTERNS["high"]:
            if re.search(pattern, task_lower):
                return "high"

        for pattern in COMPLEXITY_PATTERNS["medium"]:
            if re.search(pattern, task_lower):
                return "medium"

        for pattern in COMPLEXITY_PATTERNS["low"]:
            if re.search(pattern, task_lower):
                return "low"

        # Length-based fallback
        if len(task) > 3000:
            return "high"
        elif len(task) > 1000:
            return "medium"
        return "low"

    def _detect_ambiguity(self, task: str) -> float:
        """
        Heuristic ambiguity score 0..1.
        Ambiguous tasks should go remote.
        """
        task_lower = task.lower()
        score = 0.0

        # Vague prompts
        vague_words = [
            "something", "anything", "whatever", "stuff",
            "thing", "somehow", "maybe", "perhaps",
        ]
        for w in vague_words:
            if re.search(rf"\b{w}\b", task_lower):
                score += 0.05

        # Missing context indicators
        if len(task) < 50:
            score += 0.20

        # Contradictory or confusing patterns
        confusing = [
            r"\bbut\b.*\bbut\b",  # multiple "but"
            r"\bnot\s+sure\b",
            r"\bi\s+guess\b",
            r"\bor\s+something\b",
        ]
        for pat in confusing:
            if re.search(pat, task_lower):
                score += 0.15

        return min(1.0, score)

    def _detect_multi_step(self, task: str) -> bool:
        """Detect if the task requires multiple steps."""
        task_lower = task.lower()
        indicators = [
            r"first.*then|first.*next|step\s+\d",
            r"after\s+that|finally|lastly",
            r"and\s+then|followed\s+by",
            r"multiple\s+(steps|tasks|parts)",
            r"do\s+all\s+of\s+the\s+following",
        ]
        for pat in indicators:
            if re.search(pat, task_lower):
                return True
        return False

    def _domain_known(self, task: str) -> bool:
        """
        Check if we've likely seen this domain before.
        Very obscure/specialized domains should go remote.
        """
        task_lower = task.lower()

        # Common domains we can handle locally
        common_domains = [
            "python", "javascript", "react", "sql", "api",
            "data", "machine learning", "web", "http",
            "text", "summary", "code", "function",
            "write", "explain", "describe", "list",
            "math", "science", "history", "english",
            "translate", "classify", "extract",
        ]

        for domain in common_domains:
            if domain in task_lower:
                return True

        # Very specialized domains
        obscure_patterns = [
            r"\b(verilog|vhdl|assembly|fortran|cobol)\b",
            r"\b(proprietary|internal\s+api|custom\s+protocol)\b",
        ]
        for pat in obscure_patterns:
            if re.search(pat, task_lower):
                return False

        return True  # default: assume known

    # ------------------------------------------------------------------
    # Embedding-based similarity
    # ------------------------------------------------------------------

    def _lazy_init(self) -> None:
        """Lazy-load the embedding model (first use only).
        Gracefully degrades to rule-based only if embedding model is unavailable."""
        import os

        # Skip embedding model if explicitly disabled or on Windows without GPU
        if os.environ.get("TOKENWISE_SKIP_EMBEDDING", "").lower() in ("1", "true"):
            logger.info("Embedding model disabled via TOKENWISE_SKIP_EMBEDDING; using rule-based only")
            self._initialized = True
            return

        try:
            from sentence_transformers import SentenceTransformer

            logger.info("Loading embedding model: %s", self._embedding_model_name)
            self._model = SentenceTransformer(self._embedding_model_name)
            self._precompute_templates()
            logger.info(
                "Embedding model loaded (%d templates)",
                len(self._template_embeddings),
            )
        except ImportError:
            logger.warning(
                "sentence-transformers not installed; "
                "using rule-based classification only"
            )
        except OSError:
            logger.warning(
                "Could not load embedding model (OS error); "
                "using rule-based classification only"
            )
        except Exception as exc:
            logger.warning(
                "Could not load embedding model (%s); "
                "using rule-based classification only",
                type(exc).__name__,
            )
        finally:
            self._initialized = True

    def _precompute_templates(self) -> None:
        """Precompute embeddings for all task templates."""
        if self._model is None:
            return
        for ttype, templates in TASK_TEMPLATES.items():
            combined = " ".join(templates)
            self._template_embeddings[ttype] = self._model.encode(
                combined, convert_to_numpy=True
            )

    def _compute_similarity(self, task: str, task_type: str) -> float:
        """
        Compute cosine similarity to the closest known task template.
        Returns 0.0 if embedding model is unavailable.
        """
        if self._model is None or not self._template_embeddings:
            return 0.0

        try:
            task_emb = self._model.encode(task, convert_to_numpy=True)

            best_sim = 0.0
            for ttype, tpl_emb in self._template_embeddings.items():
                sim = float(
                    np.dot(task_emb, tpl_emb)
                    / (np.linalg.norm(task_emb) * np.linalg.norm(tpl_emb) + 1e-8)
                )
                if sim > best_sim:
                    best_sim = sim

            return round(best_sim, 4)
        except Exception:
            return 0.0
