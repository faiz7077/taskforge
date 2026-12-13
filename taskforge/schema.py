"""The task record that flows through every pipeline stage."""

from __future__ import annotations

import hashlib
import re
from dataclasses import asdict, dataclass, field, fields

REQUIRED_FIELDS = ("entry_point", "prompt", "starter_code", "golden_solution", "tests")


@dataclass
class Task:
    """One RL sample: a prompt, a golden solution and a set of tests."""

    task_id: str
    family: str
    prompt: str
    entry_point: str
    starter_code: str
    golden_solution: str
    tests: str
    metadata: dict = field(default_factory=dict)
    validation: dict = field(default_factory=dict)
    evaluation: dict = field(default_factory=dict)
    status: str = "generated"

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Task":
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in known})

    @classmethod
    def create(cls, family: str, parts: dict, metadata: dict | None = None) -> "Task":
        return cls(
            task_id=make_task_id(family, parts["prompt"]),
            family=family,
            prompt=parts["prompt"].strip(),
            entry_point=parts["entry_point"].strip(),
            starter_code=parts["starter_code"].strip() + "\n",
            golden_solution=parts["golden_solution"].strip() + "\n",
            tests=parts["tests"].strip() + "\n",
            metadata=dict(metadata or {}),
        )


def slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-") or "task"


def make_task_id(family: str, prompt: str) -> str:
    digest = hashlib.sha256(" ".join(prompt.split()).encode()).hexdigest()[:10]
    return f"{slugify(family)}-{digest}"
