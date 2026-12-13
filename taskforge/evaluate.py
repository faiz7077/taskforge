"""Stage 3: run the target model N times per task and measure its solve rate."""

from __future__ import annotations

import asyncio
import re

from .llm import LLMError
from .metrics import pass_at_k, wilson_interval
from .schema import Task

SOLVER_SYSTEM = "You are an expert Python programmer. Solve the task exactly as specified."

SOLVER_USER = """{prompt}

Starter code:
```python
{starter}
```

Return the complete module implementing `{entry_point}` (standard library only) in a single ```python code block."""

_CODE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.S)


def extract_code(text: str, entry_point: str) -> str | None:
    blocks = [b for b in _CODE_RE.findall(text) if f"def {entry_point}" in b]
    if blocks:
        return blocks[-1]
    return text if f"def {entry_point}" in text else None


async def evaluate(task: Task, llm, sandbox, attempts: int = 5, temperature: float = 0.8) -> dict:
    messages = [
        {"role": "system", "content": SOLVER_SYSTEM},
        {"role": "user", "content": SOLVER_USER.format(
            prompt=task.prompt, starter=task.starter_code.strip(), entry_point=task.entry_point)},
    ]

    async def attempt(i: int) -> dict:
        try:
            completion = await llm.complete(
                messages, temperature=temperature, cache_key=f"solve:{task.task_id}:{i}", purpose="solve"
            )
        except LLMError as e:
            return {"attempt": i, "status": "llm_error", "error": str(e)[:200]}
        code = extract_code(completion.text, task.entry_point)
        if code is None:
            return {"attempt": i, "status": "no_code", "solved": False, "tests_passed": 0}
        result = await sandbox.run(code, task.tests)
        record = {
            "attempt": i,
            "status": "ok",
            "solved": result.all_passed,
            "tests_passed": result.passed,
            "tests_total": result.total,
            "timed_out": result.timed_out,
            "error": result.error,
            "failing": result.failing[:5],
        }
        if result.all_passed:
            record["code"] = code[:8000]  # kept so the harden stage can target it
        return record

    runs = await asyncio.gather(*(attempt(i) for i in range(attempts)))
    scored = [r for r in runs if r["status"] != "llm_error"]  # infra errors are not model failures
    n = len(scored)
    c = sum(bool(r.get("solved")) for r in scored)
    total_tests = max((r.get("tests_total") or 0 for r in scored), default=0) or 1
    task.evaluation = {
        "target_model": llm.model,
        "attempts": n,
        "llm_errors": attempts - n,
        "solved": c,
        "solve_rate": round(c / n, 3) if n else None,
        "pass@1": round(pass_at_k(n, c, 1), 3),
        f"pass@{n}": round(pass_at_k(n, c, n), 3),
        "solve_rate_ci95": wilson_interval(c, n),
        "mean_partial_credit": round(sum(r.get("tests_passed", 0) for r in scored) / (n * total_tests), 3) if n else None,
        "runs": runs,
    }
    return task.evaluation
