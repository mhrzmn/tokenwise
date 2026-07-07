"""
Tests for the TokenWise routing engine.
Run with: pytest tests/ -v
"""
import asyncio
import pytest

from tokenwise.router.engine import RoutingEngine, RoutingDecision, RouteTarget
from tokenwise.router.classifier import TaskClassifier
from tokenwise.tasks.registry import TaskRegistry
from tokenwise.config.settings import AppConfig


# -- Test data --
SIMPLE_TASKS = [
    "Summarize this article about climate change",
    "What is the capital of France?",
    "Translate 'hello' to Spanish",
    "Classify this email as spam or not spam",
    "What is 25% of 400?",
    "Extract names from this text: John met Mary",
]

COMPLEX_TASKS = [
    "Explain the chain of events that led to World War I",
    "Write a Python function to implement a red-black tree",
    "Prove that the square root of 2 is irrational",
    "Analyze this dataset and find correlations between variables",
    "Create a detailed project plan for launching a mobile app",
    "Write a short story about a robot discovering emotions",
]


class TestTaskRegistry:
    def test_loads_definitions(self):
        registry = TaskRegistry()
        assert registry.task_count > 0

    def test_local_capable_tasks(self):
        registry = TaskRegistry()
        local_tasks = registry.get_local_capable()
        assert len(local_tasks) > 0
        for task in local_tasks:
            assert task.local_capable is True

    def test_remote_only_tasks(self):
        registry = TaskRegistry()
        remote_tasks = registry.get_remote_only()
        for task in remote_tasks:
            assert task.local_capable is False

    def test_keyword_lookup(self):
        registry = TaskRegistry()
        keywords = registry.get_all_keywords()
        assert "summarize" in keywords


class TestTaskClassifier:
    def test_init(self):
        classifier = TaskClassifier()
        assert classifier is not None

    def test_classify_returns_features(self):
        classifier = TaskClassifier()
        features = classifier.classify("Summarize this article")
        assert features.task_type != ""
        assert features.input_length > 0
        assert features.complexity_label in ("low", "medium", "high")

    def test_simple_task_routing(self):
        classifier = TaskClassifier()
        for task in SIMPLE_TASKS:
            features = classifier.classify(task)
            # At minimum, it should not crash
            assert features.input_length > 0
            assert 0.0 <= features.ambiguity <= 1.0

    def test_complex_tasks_have_features(self):
        classifier = TaskClassifier()
        for task in COMPLEX_TASKS:
            features = classifier.classify(task)
            assert features.input_length > 0


class TestRoutingEngine:
    def test_init(self):
        engine = RoutingEngine()
        assert engine is not None

    def test_route_returns_decision(self):
        engine = RoutingEngine()
        decision = engine.route("What is 2+2?")
        assert isinstance(decision, RoutingDecision)
        assert decision.target in (RouteTarget.LOCAL, RouteTarget.REMOTE)
        assert decision.confidence > 0.0

    def test_simple_tasks_prefer_local(self):
        engine = RoutingEngine()
        local_count = 0
        for task in SIMPLE_TASKS:
            decision = engine.route(task)
            if decision.target == RouteTarget.LOCAL:
                local_count += 1
        # Most simple tasks should route locally
        assert local_count >= len(SIMPLE_TASKS) * 0.4

    def test_decision_has_metadata(self):
        engine = RoutingEngine()
        decision = engine.route("Summarize this text")
        assert decision.reasoning != ""
        assert decision.estimated_local_tokens > 0
        assert decision.metadata is not None

    def test_token_budget(self):
        engine = RoutingEngine()
        engine.set_token_budget(100)
        assert engine.remaining_budget == 100
        engine.record_usage(30)
        assert engine.remaining_budget == 70

    def test_decision_history(self):
        engine = RoutingEngine()
        engine.route("Task 1")
        engine.route("Task 2")
        history = engine.decision_history
        assert len(history) == 2


class TestConfig:
    def test_default_config(self):
        config = AppConfig()
        assert config.local.port == 8000
        assert config.router.local_confidence_threshold > 0

    def test_config_values(self):
        config = AppConfig()
        assert config.remote.base_url == "https://api.fireworks.ai/inference/v1"
        assert config.demo_port == 7860
        assert config.router.complexity_weight > 0


# -- Benchmark --
async def run_benchmark_suite():
    """Run a comprehensive benchmark of the routing engine."""
    print("=" * 60)
    print("TokenWise Routing Engine Benchmark")
    print("=" * 60)

    engine = RoutingEngine()
    registry = TaskRegistry()

    print(f"\nLoaded {registry.task_count} task definitions")
    print(f"  Local-capable: {len(registry.get_local_capable())}")
    print(f"  Remote-only:   {len(registry.get_remote_only())}")

    test_cases = SIMPLE_TASKS + COMPLEX_TASKS
    print(f"\nRunning {len(test_cases)} test cases...\n")
    print(f"{'Task':<55} {'Route':<8} {'Conf':>8}")
    print("-" * 75)

    local_count = remote_count = 0
    for task in test_cases:
        decision = engine.route(task)
        route = decision.target.value
        if decision.target == RouteTarget.LOCAL:
            local_count += 1
        else:
            remote_count += 1
        print(f"{task[:52]:<55} {route:<8} {decision.confidence:>8.3f}")

    print("-" * 75)
    print(f"Local:  {local_count}/{len(test_cases)} ({100*local_count/len(test_cases):.0f}%)")
    print(f"Remote: {remote_count}/{len(test_cases)} ({100*remote_count/len(test_cases):.0f}%)")
    print(f"\nEstimated savings: {100*local_count/len(test_cases):.0f}% of tasks at ZERO tokens")
    print("=" * 60)


if __name__ == "__main__":
    asyncio.run(run_benchmark_suite())
