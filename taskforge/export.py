"""Stage 5: deliver datasets as JSONL, Parquet and executable RL environments."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from .sandbox import RUNNER
from .schema import Task

DOCKERFILE = """FROM python:3.11-slim
WORKDIR /app
COPY solution.py /app/solution.py
"""

RUN_TESTS = """#!/bin/sh
# Reward for this environment: fraction of hidden tests passed (1.0 = solved).
# usage: ./run_tests.sh [path/to/solution.py]   (default: environment/solution.py)
set -eu
HERE=$(cd "$(dirname "$0")" && pwd)
SOL=${1:-$HERE/environment/solution.py}
WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT
cp "$SOL" "$WORK/solution.py"
cp "$HERE/tests/test_solution.py" "$HERE/tests/runner.py" "$WORK/"
cd "$WORK"
echo local | python3 -I runner.py | sed 's/^__TASKFORGE_RESULT__local://'
"""


def dataset_row(task: Task) -> dict:
    ev = task.evaluation
    return {
        "task_id": task.task_id,
        "family": task.family,
        "prompt": task.prompt,
        "entry_point": task.entry_point,
        "starter_code": task.starter_code,
        "golden_solution": task.golden_solution,
        "tests": task.tests,
        "target_model": ev.get("target_model"),
        "attempts": ev.get("attempts"),
        "solve_rate": ev.get("solve_rate"),
        "solve_rate_ci_low": ev.get("solve_rate_ci95", [None, None])[0],
        "solve_rate_ci_high": ev.get("solve_rate_ci95", [None, None])[1],
        "status": task.status,
        "metadata": json.dumps(task.metadata, sort_keys=True),
    }


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_parquet(path: Path, rows: list[dict]) -> None:
    schema = pa.schema([
        ("task_id", pa.string()), ("family", pa.string()), ("prompt", pa.string()),
        ("entry_point", pa.string()), ("starter_code", pa.string()), ("golden_solution", pa.string()),
        ("tests", pa.string()), ("target_model", pa.string()), ("attempts", pa.int32()),
        ("solve_rate", pa.float64()), ("solve_rate_ci_low", pa.float64()), ("solve_rate_ci_high", pa.float64()),
        ("status", pa.string()), ("metadata", pa.string()),
    ])
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), path, compression="zstd")


def write_environment(root: Path, task: Task) -> Path:
    """A self-contained, runnable RL environment (TerminalBench-like layout)."""
    env = root / task.task_id
    (env / "environment").mkdir(parents=True, exist_ok=True)
    (env / "tests").mkdir(exist_ok=True)
    (env / "solution").mkdir(exist_ok=True)

    (env / "prompt.md").write_text(
        f"{task.prompt}\n\nEdit `environment/solution.py` and implement `{task.entry_point}`.\n"
    )
    (env / "task.json").write_text(json.dumps({
        "task_id": task.task_id,
        "family": task.family,
        "entry_point": task.entry_point,
        "reward": "fraction of tests in tests/test_solution.py that pass; 1.0 = solved",
        "timeout_sec": 10,
        "target_model": task.evaluation.get("target_model"),
        "solve_rate": task.evaluation.get("solve_rate"),
    }, indent=2) + "\n")
    (env / "environment" / "solution.py").write_text(task.starter_code)
    (env / "environment" / "Dockerfile").write_text(DOCKERFILE)
    (env / "solution" / "solution.py").write_text(task.golden_solution)  # hidden from the agent
    (env / "tests" / "test_solution.py").write_text(task.tests)
    shutil.copy(RUNNER, env / "tests" / "runner.py")
    script = env / "run_tests.sh"
    script.write_text(RUN_TESTS)
    os.chmod(script, 0o755)
    return env


def export_run(run_dir: Path, tasks: list[Task]) -> dict:
    run_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(run_dir / "all_tasks.jsonl", [t.to_dict() for t in tasks])  # full audit trail
    shipped = [t for t in tasks if t.status == "ship"]
    rows = [dataset_row(t) for t in shipped]
    write_jsonl(run_dir / "dataset.jsonl", rows)
    write_parquet(run_dir / "dataset.parquet", rows)
    for t in shipped:
        write_environment(run_dir / "envs", t)
    return {"shipped": len(shipped), "files": ["all_tasks.jsonl", "dataset.jsonl", "dataset.parquet", "envs/"]}
