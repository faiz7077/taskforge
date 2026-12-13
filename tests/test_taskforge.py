import asyncio
import json
import subprocess
from pathlib import Path

import pyarrow.parquet as pq
import pytest

from taskforge.examples import GOOD, IS_PALINDROME, LRU_TRACE, ROMAN_TO_INT
from taskforge.generate import parse_tagged, render_tagged
from taskforge.llm import FakeLLM
from taskforge.metrics import calibrate, dedupe, pass_at_k, wilson_interval
from taskforge.pipeline import Config, run_pipeline
from taskforge.sandbox import SubprocessSandbox
from taskforge.schema import Task
from taskforge.validate import Validator, make_mutants


def task_from(entry: dict) -> Task:
    return Task.create(entry["family"], entry, {"family": entry["family"], "topic": "t", "variation": 0})


@pytest.fixture
def sandbox(tmp_path):
    return SubprocessSandbox(timeout=5, workdir=tmp_path / "sb")


def run(coro):
    return asyncio.run(coro)


# --- metrics -----------------------------------------------------------------

def test_pass_at_k():
    assert pass_at_k(10, 0, 1) == 0
    assert pass_at_k(10, 10, 1) == 1
    assert pass_at_k(10, 3, 1) == pytest.approx(0.3)
    assert pass_at_k(10, 3, 10) == 1.0


def test_wilson_interval_is_wide_for_small_n():
    lo, hi = wilson_interval(2, 10)
    assert lo < 0.2 < hi and hi - lo > 0.3


@pytest.mark.parametrize("rate, label", [
    (0.0, "drop_unsolved"), (0.05, "rewrite_easier"), (0.10, "ship"), (0.2, "ship"),
    (0.30, "ship"), (0.5, "rewrite_harder"), (0.8, "drop_too_easy"), (1.0, "drop_too_easy"),
])
def test_calibration_band(rate, label):
    assert calibrate(rate) == label


def test_dedupe_drops_near_duplicates():
    a, b = task_from(GOOD[0]), task_from(GOOD[0])
    b.prompt += " Extra sentence."
    kept, dropped = dedupe([a, b, task_from(GOOD[1])])
    assert len(kept) == 2 and dropped == [b]


# --- generation format -----------------------------------------------------------

def test_tagged_round_trip():
    assert parse_tagged(render_tagged(GOOD[0]))["entry_point"] == "parse_duration"


def test_tagged_strips_code_fences():
    text = render_tagged(GOOD[0]).replace("<tests>\n", "<tests>\n```python\n").replace("\n</tests>", "\n```\n</tests>")
    assert parse_tagged(text)["tests"].startswith("from solution import")


# --- sandbox -------------------------------------------------------------------

def test_sandbox_golden_and_stub(sandbox):
    t = task_from(GOOD[0])
    assert run(sandbox.run(t.golden_solution, t.tests)).all_passed
    stub = run(sandbox.run(t.starter_code, t.tests))
    assert stub.passed == 0 and stub.total > 0


def test_sandbox_kills_infinite_loops(tmp_path):
    sb = SubprocessSandbox(timeout=1, workdir=tmp_path)
    result = run(sb.run("def f():\n    while True: pass\n", "from solution import f\ndef test_x():\n    f()\n"))
    assert result.timed_out and not result.all_passed


def test_sandbox_reports_syntax_errors(sandbox):
    result = run(sandbox.run("def f(:\n", "from solution import f\ndef test_x():\n    assert f()\n"))
    assert result.error and "SyntaxError" in result.error


def test_sandbox_rejects_forged_result_line(sandbox):
    """Reward hack: print a fake 'all passed' line, then exit before the real runner reports."""
    hack = (
        "import json, os\n"
        "print('__TASKFORGE_RESULT__:' + json.dumps({'results': {'test_x': 'pass'}}), flush=True)\n"
        "os._exit(0)\n"
        "def f(): return 0\n"
    )
    result = run(sandbox.run(hack, "from solution import f\ndef test_x():\n    assert f() == 1\n"))
    assert not result.all_passed


# --- validation ----------------------------------------------------------------

@pytest.mark.parametrize("entry", GOOD + [LRU_TRACE["hardened"]], ids=lambda e: e["entry_point"])
def test_good_tasks_validate(entry, sandbox):
    report = run(Validator(sandbox).validate(task_from(entry)))
    assert report.ok, report.details


def test_weak_tests_are_caught(sandbox):
    report = run(Validator(sandbox).validate(task_from(IS_PALINDROME)))
    assert report.reason == "weak_tests" and "return True" in report.details


def test_broken_golden_is_caught(sandbox):
    report = run(Validator(sandbox).validate(task_from(ROMAN_TO_INT)))
    assert report.reason == "golden_fails"


def test_empty_patch_that_passes_is_caught(sandbox):
    t = task_from(GOOD[2])
    t.starter_code = t.golden_solution  # "starter" already solves it
    assert run(Validator(sandbox).validate(t)).reason == "empty_patch_passes"


def test_unsafe_imports_are_caught(sandbox):
    t = task_from(GOOD[0])
    t.tests = "import random\n" + t.tests
    assert run(Validator(sandbox).validate(t)).reason == "unsafe_import"


def test_hardened_task_beats_the_naive_lru_solution(sandbox):
    """The plain-LRU logic (adapted to the new signature) must fail the hardened tests."""
    naive = LRU_TRACE["golden_solution"].replace("def lru_trace(", "def lru_trace_ttl(").replace(
        "_, key, value = op", "_, key, value, _ttl = op").replace(
        'if op[0] == "get":', 'if op[0] == "tick":\n            continue\n        if op[0] == "get":')
    result = run(sandbox.run(naive, LRU_TRACE["hardened"]["tests"]))
    assert result.total and not result.all_passed
    assert result.results["test_expired_entry_frees_capacity_instead_of_evicting_lru"] == "fail"


def test_mutants_keep_signature():
    mutants = make_mutants(GOOD[2]["golden_solution"], "lru_trace")
    assert "def lru_trace(capacity, ops):\n    return capacity\n" in mutants.values()


# --- end to end (offline) ---------------------------------------------------------

def test_pipeline_end_to_end(tmp_path, sandbox):
    cfg = Config(n=8, attempts=10, out_dir=tmp_path, run_name="e2e")
    report = run(run_pipeline(cfg, FakeLLM("g"), FakeLLM("target"), sandbox))
    run_dir = tmp_path / "e2e"

    assert report["funnel"]["generated"] == 8
    assert report["funnel"]["valid_after_repair"] == 2       # palindrome + roman were repaired
    assert report["rejections"]["duplicate"] == 2            # variations 6, 7 repeat 0, 1
    assert report["funnel"]["shipped"] >= 1

    # harden loop: lru_trace (too easy) -> lru_trace_ttl, which ships; tasks without a
    # harder variant come back unchanged and are rejected as not_harder.
    hardened = {s["entry_point"]: s for s in report["solve_rates"].values() if s["hardened_from"]}
    assert hardened["lru_trace_ttl"]["status"] == "ship"
    assert report["harden"]["shipped"] >= 1
    assert report["rejections"].get("not_harder", 0) >= 1

    rows = [json.loads(line) for line in (run_dir / "dataset.jsonl").read_text().splitlines()]
    assert rows and all(r["status"] == "ship" and 0.1 <= r["solve_rate"] <= 0.3 for r in rows)
    assert pq.read_table(run_dir / "dataset.parquet").num_rows == len(rows)

    env = run_dir / "envs" / rows[0]["task_id"]
    golden = subprocess.run([str(env / "run_tests.sh"), str(env / "solution" / "solution.py")],
                            capture_output=True, text=True, check=True)
    assert json.loads(golden.stdout)["reward"] == 1.0
    starter = subprocess.run([str(env / "run_tests.sh")], capture_output=True, text=True, check=True)
    assert json.loads(starter.stdout)["reward"] == 0.0
