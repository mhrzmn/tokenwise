"""
Task Registry — loads and manages task definitions.
Extensible: add new tasks to definitions.yaml without touching code.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import yaml

from ..config.settings import get_config

logger = logging.getLogger(__name__)


class TaskDefinition:
    """A single task type definition."""

    def __init__(self, data: dict):
        self.id: str = data["id"]
        self.name: str = data["name"]
        self.description: str = data["description"]
        self.category: str = data.get("category", "general")
        self.complexity: float = data.get("complexity", 0.5)
        self.local_capable: bool = data.get("local_capable", True)
        self.keywords: list[str] = data.get("keywords", [])
        self.example_prompts: list[str] = data.get("example_prompts", [])

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "name": self.name,
            "description": self.description,
            "category": self.category,
            "complexity": self.complexity,
            "local_capable": self.local_capable,
            "keywords": self.keywords,
            "example_prompts": self.example_prompts,
        }


class TaskRegistry:
    """Registry of all known task types."""

    def __init__(self, definitions_path: Optional[str] = None):
        self._definitions_path = definitions_path or get_config().task_definitions_path
        self._tasks: dict[str, TaskDefinition] = {}
        self._load()

    def _load(self) -> None:
        """Load task definitions from YAML."""
        path = Path(self._definitions_path)
        if not path.exists():
            logger.warning("Task definitions not found at %s, using defaults", path)
            self._load_defaults()
            return

        with open(path, encoding="utf-8") as f:
            data = yaml.safe_load(f)

        for task_data in data.get("tasks", []):
            task = TaskDefinition(task_data)
            self._tasks[task.id] = task

        logger.info("Loaded %d task definitions from %s", len(self._tasks), path)

    def _load_defaults(self) -> None:
        """Minimal built-in defaults."""
        defaults = [
            TaskDefinition({
                "id": "general", "name": "General",
                "description": "General purpose task", "complexity": 0.5,
                "local_capable": True, "keywords": [],
            }),
        ]
        for t in defaults:
            self._tasks[t.id] = t

    def get(self, task_id: str) -> Optional[TaskDefinition]:
        return self._tasks.get(task_id)

    def list_all(self) -> list[TaskDefinition]:
        return list(self._tasks.values())

    def get_local_capable(self) -> list[TaskDefinition]:
        return [t for t in self._tasks.values() if t.local_capable]

    def get_remote_only(self) -> list[TaskDefinition]:
        return [t for t in self._tasks.values() if not t.local_capable]

    @property
    def task_count(self) -> int:
        return len(self._tasks)

    def get_all_keywords(self) -> dict[str, str]:
        """Return mapping of keyword -> task_id for quick matching."""
        mapping = {}
        for task in self._tasks.values():
            for kw in task.keywords:
                mapping[kw.lower()] = task.id
        return mapping

    def get_all_example_texts(self) -> list[tuple[str, str]]:
        """Return (example_text, task_id) pairs for embedding comparison."""
        pairs = []
        for task in self._tasks.values():
            for example in task.example_prompts:
                pairs.append((example, task.id))
        return pairs
