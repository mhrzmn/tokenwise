"""
AMD Hackathon Track 1 — Sample Task Evaluation Script.

Runs the 10 official sample tasks through the TokenWise routing agent and
saves structured results for submission review.

Usage:
    # Dry-run (no API key needed — classification + routing decisions only)
    python tests/test_sample_tasks.py --dry-run

    # Live run through the agent (needs FIREWORKS_API_KEY)
    python tests/test_sample_tasks.py

    # Live run using DeepSeek V4 Pro as the remote model
    python tests/test_sample_tasks.py --model accounts/fireworks/models/deepseek-v4-pro

*Model names*: You can also set REMOTE_MODEL env var. Default is the project default.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

# Fix Windows console encoding for Unicode box-drawing chars
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

# Allow running from project root
_PKG = Path(__file__).resolve().parent.parent
if str(_PKG.parent) not in sys.path:
    sys.path.insert(0, str(_PKG.parent))

# ---------------------------------------------------------------------------
# Official AMD Hackathon Track 1 — 10 sample tasks
# ---------------------------------------------------------------------------

SAMPLE_TASKS: list[dict] = [
    # == T01: factual_knowledge ==
    {
        "id": "T01",
        "type": "factual_knowledge",
        "prompt": (
            "Name the three primary colors in the RGB color model and "
            "briefly explain why displays use RGB instead of RYB."
        ),
        "expected": (
            "Correctly identifies red, green, and blue as the three primary colors, "
            "and explains that RGB is used in displays because screens emit light "
            "additively (additive color mixing), whereas RYB applies to subtractive "
            "mixing of physical pigments."
        ),
    },
    {
        "id": "T01b",
        "type": "factual_knowledge",
        "prompt": (
            "What is the difference between machine learning and deep learning? "
            "Briefly explain how each works."
        ),
        "expected": (
            "Distinguishes ML as algorithms that learn patterns from data (statistical "
            "or feature-based), and deep learning as a subset of ML using multi-layer "
            "neural networks. Explains that deep learning automatically extracts features "
            "from raw data, while traditional ML often requires manual feature engineering. "
            "Must make the subset relationship clear."
        ),
    },
    {
        "id": "T01c",
        "type": "factual_knowledge",
        "prompt": (
            "Explain the difference between RAM and ROM in a computer. "
            "What is each type used for?"
        ),
        "expected": (
            "RAM (Random Access Memory) is volatile and fast, used for temporary storage "
            "of active programs and data. ROM (Read-Only Memory) is non-volatile and stores "
            "permanent firmware or BIOS. Must correctly distinguish volatility, speed, and "
            "use case for both types."
        ),
    },

    # == T02: mathematical_reasoning ==
    {
        "id": "T02",
        "type": "math",
        "prompt": (
            "A warehouse starts with 2,400 units. In Q1 it sells 37% of stock. "
            "In Q2 it restocks 800 units. In Q3 it sells 640 units. "
            "How many units remain at the end of Q3?"
        ),
        "expected": (
            "Correctly arrives at 1,672 units remaining. "
            "2400 - 888 (37% of 2400) = 1512, +800 = 2312, -640 = 1672."
        ),
    },
    {
        "id": "T02b",
        "type": "math",
        "prompt": (
            "A recipe requires 3/4 cup of sugar for 12 cookies. "
            "How much sugar is needed for 30 cookies? "
            "If sugar costs $2.40 per cup, what is the total cost of sugar for 30 cookies?"
        ),
        "expected": (
            "30 cookies need (3/4 × 30/12) = 1.875 cups of sugar. "
            "Total cost = 1.875 × $2.40 = $4.50. Both answers must be correct."
        ),
    },

    # == T03: sentiment_classification ==
    {
        "id": "T03",
        "type": "classification",
        "prompt": (
            "Classify the sentiment of this customer review as Positive, Negative, "
            "or Neutral and give a one-sentence reason: "
            "'The product arrived two days late and the packaging was damaged, "
            "but the item worked perfectly and customer support resolved my "
            "complaint within an hour.'"
        ),
        "expected": (
            "Classifies as Mixed, Neutral, or Positive (not Negative). "
            "One-sentence reason acknowledges both the negative experience "
            "(late delivery, damaged packaging) and the positive outcome "
            "(working product, responsive support)."
        ),
    },
    {
        "id": "T03b",
        "type": "classification",
        "prompt": (
            "Classify the sentiment of this tweet as Positive, Negative, or Neutral "
            "and give a one-sentence reason: "
            "'Just got my order. Box was dented and the manual was missing, "
            "but honestly the device itself is flawless and set up in under 5 minutes.'"
        ),
        "expected": (
            "Classifies as Mixed, Neutral, or Positive (not Negative). "
            "Reason acknowledges both negative (dented box, missing manual) "
            "and positive (flawless device, fast setup)."
        ),
    },

    # == T04: text_summarization ==
    {
        "id": "T04",
        "type": "summarization",
        "prompt": (
            "Summarize the following passage in exactly two sentences:\n\n"
            "'Machine learning is increasingly deployed in healthcare for diagnosis, "
            "treatment planning, and patient monitoring. These systems analyse medical "
            "images, predict patient deterioration, and spot patterns in electronic "
            "health records that might be missed by human clinicians. However, concerns "
            "remain about model interpretability, data privacy, liability when errors "
            "occur, and the potential for algorithmic bias to worsen existing healthcare "
            "disparities. Regulatory frameworks are still catching up with the pace of "
            "deployment, creating uncertainty for healthcare providers and technology "
            "developers alike.'"
        ),
        "expected": (
            "Produces exactly two sentences. Captures both the opportunity (ML assisting "
            "clinical tasks) and the key challenges (interpretability, bias, privacy, "
            "liability, regulatory lag)."
        ),
    },
    {
        "id": "T04b",
        "type": "summarization",
        "prompt": (
            "Summarize the following passage in exactly three bullet points, "
            "each no longer than 15 words:\n\n"
            "'Remote work has transformed how companies operate globally. Employees gain "
            "flexibility and reduced commute times, leading to reported improvements in "
            "work-life balance. However, challenges persist around collaboration, company "
            "culture, and the blurring of personal and professional boundaries. "
            "Organisations are responding by investing in digital collaboration tools and "
            "rethinking office space as a hub for social and creative work rather than "
            "daily attendance.'"
        ),
        "expected": (
            "Exactly three bullet points, each under 15 words. Covers: (1) benefits "
            "(flexibility, work-life balance), (2) challenges (collaboration, culture, "
            "boundaries), (3) organizational response (digital tools, reimagined office)."
        ),
    },

    # == T05: named_entity_recognition ==
    {
        "id": "T05",
        "type": "named_entity_recognition",
        "prompt": (
            "Extract all named entities from the following text and label each as "
            "PERSON, ORGANIZATION, LOCATION, or DATE:\n\n"
            "'On March 15 2023, Sundar Pichai announced that Google would open a new "
            "AI research lab in Zurich, partnering with ETH Zurich to focus on large "
            "language model safety.'"
        ),
        "expected": (
            "Correctly identifies all five entities: Sundar Pichai (PERSON), "
            "March 15 2023 (DATE), Google (ORGANIZATION), Zurich (LOCATION), "
            "ETH Zurich (ORGANIZATION). All five must be present with correct labels."
        ),
    },
]


@dataclass
class TaskResult:
    """Result of running one sample task through the agent."""
    task_id: str
    task_type: str
    prompt: str
    response: str = ""
    route: str = ""
    model: str = ""
    tokens_total: int = 0
    tokens_cost: int = 0  # scored tokens (remote only)
    latency_ms: float = 0.0
    cost_usd: float = 0.0
    routing_confidence: float = 0.0
    routing_reasoning: str = ""
    complexity_label: str = ""
    error: str = ""


# ---------------------------------------------------------------------------
# Dry-run: classification + routing only (no API calls, no cost)
# ---------------------------------------------------------------------------

def run_dry_run() -> list[TaskResult]:
    """Test classification and routing decisions without making any API calls."""
    from tokenwise.router.classifier import TaskClassifier
    from tokenwise.router.engine import RoutingEngine
    from tokenwise.config.settings import get_config

    config = get_config()
    classifier = TaskClassifier(embedding_model=config.router.embedding_model)
    router = RoutingEngine()

    results: list[TaskResult] = []

    print("=" * 80)
    print("TokenWise — DRY RUN (classification + routing, NO API calls)")
    print(f"Embedding model: {config.router.embedding_model}")
    print(f"Router threshold: {config.router.local_confidence_threshold}")
    print("=" * 80)

    for task in SAMPLE_TASKS:
        tid = task["id"]
        ttype = task["type"]
        prompt = task["prompt"]

        print(f"\n{'=' * 60}")
        print(f"[{tid}] {ttype}")
        print(f"Prompt: {prompt[:100]}...")

        # Classification
        features = classifier.classify(prompt, ttype)
        print(f"  → Classified as: {features.task_type}")
        print(f"  → Complexity: {features.complexity_label}")
        print(f"  → Ambiguity: {features.ambiguity:.2f}")
        print(f"  → Multi-step: {features.is_multi_step}")
        print(f"  → Similarity to known: {features.similarity_to_known:.2f}")

        # Routing decision
        decision = router.route(prompt, ttype)
        print(f"  → Route: {decision.target.value.upper()} (confidence={decision.confidence:.3f})")
        print(f"  → Reasoning: {decision.reasoning}")
        print(f"  → Est. local tokens: {decision.estimated_local_tokens}")
        print(f"  → Est. remote tokens: {decision.estimated_remote_tokens}")

        results.append(TaskResult(
            task_id=tid,
            task_type=ttype,
            prompt=prompt,
            route=decision.target.value,
            routing_confidence=decision.confidence,
            routing_reasoning=decision.reasoning,
            complexity_label=features.complexity_label,
        ))

    return results


# ---------------------------------------------------------------------------
# Live run: full agent execution with remote model
# ---------------------------------------------------------------------------

async def run_live(model_name: str = "") -> list[TaskResult]:
    """Run all sample tasks through the TokenWise agent with live remote model."""
    from tokenwise.agent import TokenWiseAgent

    if model_name:
        os.environ["REMOTE_MODEL"] = model_name

    agent = TokenWiseAgent()
    results: list[TaskResult] = []

    print("=" * 80)
    print("TokenWise — LIVE EVALUATION")
    print(f"Remote model: {os.environ.get('REMOTE_MODEL', agent.config.remote.model_name)}")
    print(f"API endpoint: {agent.config.remote.base_url}")
    print("=" * 80)

    for task in SAMPLE_TASKS:
        tid = task["id"]
        ttype = task["type"]
        prompt = task["prompt"]

        print(f"\n{'=' * 60}")
        print(f"[{tid}] {ttype} — running...")

        t0 = time.perf_counter()
        try:
            resp = await agent.run(prompt)
            elapsed = (time.perf_counter() - t0) * 1000

            print(f"  → Route: {resp.route}")
            print(f"  → Model: {resp.model}")
            print(f"  → Tokens: {resp.tokens_total} (scored: {resp.tokens_cost})")
            print(f"  → Cost: ${resp.cost_usd:.6f}")
            print(f"  → Latency: {resp.latency_ms:.0f}ms")
            print(f"  → Response: {resp.text[:200]}...")

            results.append(TaskResult(
                task_id=tid,
                task_type=ttype,
                prompt=prompt,
                response=resp.text,
                route=resp.route,
                model=resp.model,
                tokens_total=resp.tokens_total,
                tokens_cost=resp.tokens_cost,
                latency_ms=resp.latency_ms,
                cost_usd=resp.cost_usd,
                routing_confidence=(
                    resp.routing_decision.confidence if resp.routing_decision else 0
                ),
                routing_reasoning=(
                    resp.routing_decision.reasoning if resp.routing_decision else ""
                ),
            ))

        except Exception as e:
            print(f"  → ERROR: {e}")
            results.append(TaskResult(
                task_id=tid,
                task_type=ttype,
                prompt=prompt,
                error=str(e),
            ))

    # Print summary
    print(f"\n{'=' * 80}")
    print("SESSION SUMMARY")
    summary = agent.get_session_summary()
    for k, v in summary.items():
        print(f"  {k}: {v}")

    return results


# ---------------------------------------------------------------------------
# Result output
# ---------------------------------------------------------------------------

def save_results(results: list[TaskResult], filename: str = "sample_task_results.json"):
    """Save results as JSON."""
    out_path = Path(__file__).resolve().parent.parent / filename
    data = []
    for r in results:
        data.append({
            "task_id": r.task_id,
            "task_type": r.task_type,
            "prompt": r.prompt,
            "response": r.response,
            "route": r.route,
            "model": r.model,
            "tokens_total": r.tokens_total,
            "tokens_cost": r.tokens_cost,
            "latency_ms": r.latency_ms,
            "cost_usd": r.cost_usd,
            "routing_confidence": r.routing_confidence,
            "routing_reasoning": r.routing_reasoning,
            "complexity_label": r.complexity_label,
            "error": r.error,
        })
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    print(f"\nResults saved to: {out_path}")


def print_scorecard(results: list[TaskResult]):
    """Print a compact scorecard."""
    print(f"\n{'=' * 80}")
    print("SCORECARD")
    print(f"{'ID':<6} {'Type':<22} {'Route':<18} {'Tokens':>8} {'Cost':>10} {'Time':>8}")
    print("-" * 80)
    total_tokens = 0
    total_cost = 0.0
    total_time = 0.0
    errors = 0
    for r in results:
        if r.error:
            print(f"{r.task_id:<6} {r.task_type:<22} {'ERROR':<18} {'—':>8} {'—':>10} {'—':>8}")
            errors += 1
        else:
            print(
                f"{r.task_id:<6} {r.task_type:<22} "
                f"{r.route:<18} {r.tokens_total:>8} "
                f"${r.cost_usd:>9.6f} {r.latency_ms:>7.0f}ms"
            )
            total_tokens += r.tokens_cost
            total_cost += r.cost_usd
            total_time += r.latency_ms

    print("-" * 80)
    print(
        f"{'TOTAL':<6} {len(results)} tasks{'':>14} "
        f"{'':<18} {total_tokens:>8} "
        f"${total_cost:>9.6f} {total_time:>7.0f}ms"
    )
    if errors:
        print(f"  ⚠ {errors} task(s) failed")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    import argparse
    parser = argparse.ArgumentParser(
        description="AMD Hackathon Track 1 — Sample Task Evaluation"
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Classification + routing only, no API calls"
    )
    parser.add_argument(
        "--model", "-m", type=str, default="",
        help="Remote model name (e.g. accounts/fireworks/models/deepseek-v4-pro)"
    )
    parser.add_argument(
        "--output", "-o", type=str, default="sample_task_results.json",
        help="Output JSON file"
    )
    args = parser.parse_args()

    if args.dry_run:
        results = run_dry_run()
    else:
        results = asyncio.run(run_live(model_name=args.model))

    save_results(results, filename=args.output)
    print_scorecard(results)


if __name__ == "__main__":
    main()

