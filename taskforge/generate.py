"""Stage 1: an LLM authors candidate tasks; failed tasks get one repair round.

The model replies in XML-style tags instead of JSON: code inside JSON strings
needs escaping and breaks often, tags don't.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from .schema import REQUIRED_FIELDS, Task

SYSTEM = """You author hard-but-fair Python coding tasks that are used to train and evaluate frontier AI models.
A good task is one a strong model often gets WRONG, while a careful expert gets it right from the prompt alone.
Difficulty must come from precise, interacting rules and edge cases, never from vagueness or hidden requirements."""

REQUEST = """Write ONE new task.

Family: {family}
Topic: {topic}
Variation: #{variation} (pick a specific, non-textbook angle on the topic)

Requirements:
- Python 3.11, standard library only, one top-level function (named in <entry_point>).
- <prompt>: completely specifies inputs, outputs, edge cases and errors. Every test must follow from the prompt text.
- <starter_code>: only the function signature, a one-line docstring and `raise NotImplementedError`.
- <golden_solution>: a correct reference implementation that passes every test.
- <tests>: 8-15 plain functions named test_*, using bare `assert`, beginning with `from solution import <entry_point>`.
  No pytest, no randomness, no time, no I/O, no network. Check exceptions with try/except.
  Include negative cases so that constant or trivial answers fail.

Reply with exactly these tags and nothing else:
<entry_point>function_name</entry_point>
<prompt>task statement (markdown)</prompt>
<starter_code>...</starter_code>
<golden_solution>...</golden_solution>
<tests>...</tests>"""

REPAIR = """Your task failed automated validation.

Failed check: {reason}
Details:
{details}

Fix the task so it passes, keeping it hard and fair. If tests are wrong, fix the tests; if the golden solution is wrong, fix the solution; if tests are too weak, add discriminating tests.
Reply with the COMPLETE task again using exactly the same tags."""

HARDEN = """Here is a Python coding task that is too easy: the target model solved it in {rate:.0%} of attempts. We need 10-30%.

Current prompt:
<current_prompt>
{prompt}
</current_prompt>

Current golden solution:
```python
{golden}
```

One of the target model's PASSING solutions:
```python
{solution}
```

Write a HARDER version of the task so that this passing solution (and solutions like it) FAIL, while the task stays fair:
- Every new rule must be stated explicitly in the prompt. No hidden requirements, no vagueness.
- Add difficulty through interacting rules, tricky-but-specified edge cases, stricter error handling or state that must be tracked carefully. Target what a quick solver gets wrong.
- Python 3.11, standard library only, one top-level function. You may rename it if its contract changes.
- <starter_code>: only the signature, a one-line docstring and `raise NotImplementedError`.
- <tests>: 8-15 plain test_* functions with bare `assert`, beginning with `from solution import <entry_point>`; no pytest, randomness, time, I/O or network; check exceptions with try/except. The passing solution above must fail at least one test.
- Keep the golden solution and tests compact.

Reply with exactly these tags and nothing else:
<entry_point>function_name</entry_point>
<prompt>task statement (markdown)</prompt>
<starter_code>...</starter_code>
<golden_solution>...</golden_solution>
<tests>...</tests>"""

CLARIFY = """The target model attempted this task {attempts} times and solved it {rate:.0%} of the time.
Most attempts passed most tests, but these tests failed again and again:
{failing}

Example of a failing attempt:
```python
{attempt}
```

A test that fails this consistently usually checks a rule the prompt does not state clearly.
Rewrite ONLY the <prompt> so that every rule those tests check is stated explicitly and unambiguously.
- Do not change the function name, signature, tests or golden solution.
- State behaviour, not algorithms: do not include code or say how to implement it.
- Keep every existing rule; the task should stay hard, only fair.
Reply with exactly one tag and nothing else:
<prompt>the complete revised task statement (markdown)</prompt>"""

_TAG_RE = {name: re.compile(rf"<{name}>\s*(.*?)\s*</{name}>", re.S) for name in REQUIRED_FIELDS}
_FENCE_RE = re.compile(r"^```[a-zA-Z]*\n(.*?)\n?```$", re.S)


class GenerationError(ValueError):
    pass


def parse_tagged(text: str) -> dict:
    parts = {}
    for name, rx in _TAG_RE.items():
        m = rx.search(text)
        if not m or not m.group(1).strip():
            raise GenerationError(f"missing <{name}>")
        value = m.group(1).strip()
        fence = _FENCE_RE.match(value)
        parts[name] = (fence.group(1) if fence else value).strip()
    return parts


def render_tagged(task: dict | Task) -> str:
    d = task.to_dict() if isinstance(task, Task) else task
    return "\n".join(f"<{k}>\n{d[k]}\n</{k}>" for k in REQUIRED_FIELDS)


def load_seeds(path: str | Path) -> list[dict]:
    seeds = json.loads(Path(path).read_text())
    return [{"family": fam, "topic": topic} for fam, topics in seeds.items() for topic in topics]


class Generator:
    def __init__(self, llm, temperature: float = 0.9):
        self.llm = llm
        self.temperature = temperature

    def _request(self, seed: dict, variation: int) -> list[dict]:
        return [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": REQUEST.format(variation=variation, **seed)},
        ]

    async def generate(self, seed: dict, variation: int) -> Task:
        completion = await self.llm.complete(
            self._request(seed, variation),
            temperature=self.temperature,
            cache_key=f"generate:{seed['family']}:{seed['topic']}:{variation}",
            purpose="generate",
        )
        parts = parse_tagged(completion.text)
        meta = {**seed, "variation": variation, "generator": self.llm.model, "repairs": 0}
        return Task.create(seed["family"], parts, meta)

    def _followup(self, task: Task, instruction: str) -> list[dict]:
        meta = task.metadata
        seed = {"family": meta["family"], "topic": meta["topic"]}
        return self._request(seed, meta["variation"]) + [
            {"role": "assistant", "content": render_tagged(task)},
            {"role": "user", "content": instruction},
        ]

    async def harden(self, task: Task, passing_solution: str, solve_rate: float) -> Task:
        """Rewrite a too-easy task using one of the target model's passing solutions."""
        # Compact on purpose: no old tests or generation instructions, so the completion budget
        # under a tokens-per-minute limit is spent on the new task, not lost to a truncated reply.
        messages = [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": HARDEN.format(rate=solve_rate, prompt=task.prompt,
                                                      golden=task.golden_solution, solution=passing_solution[:4000])},
        ]
        completion = await self.llm.complete(
            messages, temperature=0.7, cache_key=f"harden:{task.task_id}", purpose="harden", effort="low"
        )
        parts = parse_tagged(completion.text)
        return Task.create(task.family, parts, {**task.metadata, "repairs": 0})

    async def clarify(self, task: Task, failing: list[tuple[str, int]], attempt_code: str) -> Task:
        """Rewrite only the prompt of a near-miss unsolved task so the rules its tests check are stated."""
        ev = task.evaluation
        failing_text = "\n".join(f"- {name} (failed in {count} of {ev['attempts']} attempts)" for name, count in failing)
        messages = self._followup(task, CLARIFY.format(
            attempts=ev["attempts"], rate=ev["solve_rate"], failing=failing_text, attempt=attempt_code[:3000]))
        completion = await self.llm.complete(
            messages, temperature=0.3, cache_key=f"clarify:{task.task_id}", purpose="clarify"
        )
        m = _TAG_RE["prompt"].search(completion.text)
        if not m or not m.group(1).strip():
            raise GenerationError("missing <prompt>")
        parts = {**task.to_dict(), "prompt": m.group(1).strip()}
        return Task.create(task.family, parts, {**task.metadata, "repairs": 0})

    async def repair(self, task: Task, reason: str, details: str) -> Task:
        meta = task.metadata
        messages = self._followup(task, REPAIR.format(reason=reason, details=details[:2000]))
        completion = await self.llm.complete(
            messages,
            temperature=0.3,
            cache_key=f"repair:{task.task_id}:{meta.get('repairs', 0)}",
            purpose="repair",
        )
        parts = parse_tagged(completion.text)
        return Task.create(task.family, parts, {**meta, "repairs": meta.get("repairs", 0) + 1})
