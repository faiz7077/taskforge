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


# --- TPM budget and clarify stage ------------------------------------------------

def test_completion_budget_fits_tokens_per_minute_limit():
    from taskforge.llm import GroqLLM, LLMError

    llm = GroqLLM("m", api_key="x", cache_dir=None, max_tokens=8192, tpm_limit=8000)
    budget = llm._completion_budget([{"role": "user", "content": "a" * 4500}])
    assert 1024 <= budget < 8000 - 1500          # prompt + completion must fit under the limit
    assert GroqLLM("m", api_key="x", cache_dir=None, max_tokens=8192)._completion_budget([]) == 8192
    with pytest.raises(LLMError):
        llm._completion_budget([{"role": "user", "content": "a" * 30000}])


SLUG = {
    "family": "string-parsing",
    "entry_point": "slug",
    "prompt": "Implement `slug(s)`: return the words of `s`, lowercased and joined by '-'.",
    "starter_code": 'def slug(s: str) -> str:\n    """Slugify."""\n    raise NotImplementedError\n',
    "golden_solution": 'def slug(s):\n    if not s.split():\n        raise ValueError("no words")\n'
                       '    return "-".join(s.lower().split())\n',
    "tests": "from solution import slug\n"
             "def test_basic():\n    assert slug('Hello World') == 'hello-world'\n"
             "def test_single():\n    assert slug('A') == 'a'\n"
             "def test_spaces():\n    assert slug('  a   b ') == 'a-b'\n"
             "def test_case():\n    assert slug('ABC def') == 'abc-def'\n"
             "def test_three():\n    assert slug('x y z') == 'x-y-z'\n"
             "def test_empty_raises():\n    try:\n        slug('   ')\n    except ValueError:\n        return\n"
             "    assert False, 'expected ValueError'\n",
}
NEAR_MISS = 'def slug(s):\n    return "-".join(s.lower().split())\n'   # never raises: fails test_empty_raises only


class ClarifyLLM:
    """The prompt never says empty input raises; every attempt nearly passes until it does."""

    def __init__(self, model):
        from taskforge.llm import Usage
        self.model, self.usage = model, Usage()

    async def aclose(self):
        pass

    async def complete(self, messages, *, temperature=0.7, cache_key=None, purpose=""):
        from taskforge.llm import Completion
        if purpose == "generate":
            return Completion(render_tagged(SLUG))
        if purpose == "clarify":
            return Completion(f"<prompt>{SLUG['prompt']} Raise ValueError if `s` contains no words.</prompt>")
        if purpose == "solve":
            stated = "ValueError" in messages[-1]["content"]
            attempt = int(cache_key.rsplit(":", 1)[-1])
            code = SLUG["golden_solution"] if stated and attempt < 2 else NEAR_MISS
            return Completion(f"```python\n{code}```")
        raise AssertionError(purpose)


def test_clarify_rescues_an_underspecified_task(tmp_path, sandbox):
    cfg = Config(n=1, attempts=10, out_dir=tmp_path, run_name="clarify", max_harden=0)
    report = run(run_pipeline(cfg, ClarifyLLM("g"), ClarifyLLM("t"), sandbox))
    rates = {s["entry_point"] + ("*" if s["clarified_from"] else ""): s for s in report["solve_rates"].values()}
    assert rates["slug"]["status"] == "drop_unsolved"            # 0/10, but 5/6 tests every time
    assert rates["slug*"]["solve_rate"] == 0.2 and rates["slug*"]["status"] == "ship"
    assert report["clarify"] == {"attempted": 1, "valid": 1, "shipped": 1}
    assert report["funnel"]["shipped"] == 1


# --- review, grading, warehouse, Claude backend -------------------------------------

class StubJudge:
    """Returns canned judge replies keyed by purpose."""

    model = "stub-judge"

    def __init__(self, reply):
        self.reply = reply

    async def complete(self, messages, *, temperature=0.0, cache_key=None, purpose=""):
        from taskforge.llm import Completion
        return Completion(self.reply(messages, purpose))

    async def aclose(self):
        pass


@pytest.fixture
def fake_run(tmp_path, sandbox):
    cfg = Config(n=8, attempts=10, out_dir=tmp_path, run_name="r1")
    run(run_pipeline(cfg, FakeLLM("g"), FakeLLM("target"), sandbox))
    return tmp_path / "r1"


def test_cohen_kappa():
    from taskforge.review import cohen_kappa
    assert cohen_kappa(["pass", "fail", "pass"], ["pass", "fail", "pass"]) == 1.0
    assert cohen_kappa(["pass", "fail"], ["fail", "pass"]) == -1.0
    # ordinal: off-by-one disagreements cost less with quadratic weights
    assert cohen_kappa(["0", "1", "2", "2"], ["0", "2", "2", "1"], "quadratic") > \
        cohen_kappa(["0", "1", "2", "2"], ["0", "2", "2", "1"])


def test_grading_round_trip(fake_run, tmp_path):
    import csv
    from taskforge import review

    out = tmp_path / "grading"
    info = review.make_grading_sheet(fake_run, out, n=10)
    assert info["items"] == 10 and 0 < info["passing"] < 10      # balanced sample
    key = [json.loads(line) for line in (out / "answer_key.jsonl").read_text().splitlines()]

    judge = StubJudge(lambda m, p: '<grade>{"correctness": 2, "edge_cases": 1, "spec_adherence": 2, '
                                   '"readability": 2, "verdict": "pass", "notes": "ok"}</grade>')
    assert run(review.ai_grade(out, judge))["graded"] == 10

    # a "human" who agrees with the hidden tests every time
    with open(out / "human_grades.csv", "w", newline="") as f:
        w = csv.DictWriter(f, review.SHEET_COLUMNS)
        w.writeheader()
        for k in key:
            w.writerow({"item_id": k["item_id"], "task_id": k["task_id"], "correctness": 2, "edge_cases": 2,
                        "spec_adherence": 2, "readability": 2,
                        "verdict": "pass" if k["passed_hidden_tests"] else "fail"})
    r = review.agreement_report(out)
    assert r["human_vs_hidden_tests"] == 1.0
    assert r["ai_vs_hidden_tests"] == r["verdict_agreement"] == info["passing"] / 10
    assert len(r["disagreements"]) == 10 - info["passing"]
    assert (out / "agreement.md").exists()


def test_audit_flags_unstated_rules(fake_run, tmp_path):
    from taskforge import review

    def reply(messages, purpose):
        return ('<audit>{"tests": [{"name": "test_a", "follows": true, "rule": "r", "gap": ""}, '
                '{"name": "test_b", "follows": false, "rule": "r", "gap": "not stated"}], "summary": "s"}</audit>')

    r = run(review.audit_dataset(fake_run / "dataset.jsonl", StubJudge(reply), tmp_path / "audit.jsonl"))
    assert r["audited"] == r["tasks"] >= 1 and r["fair"] == 0 and len(r["flagged"]) == r["tasks"]


def test_review_templates(fake_run, tmp_path):
    from taskforge.review import write_review_templates
    paths = write_review_templates(fake_run, tmp_path / "reviews")
    assert paths and all("Reviewer notes" in Path(p).read_text() for p in paths)


def test_warehouse_loads_runs(fake_run, tmp_path):
    from taskforge import warehouse
    db = tmp_path / "w.duckdb"
    counts = warehouse.load(fake_run.parent, db)
    assert counts["runs"] == 1 and counts["tasks"] >= 8 and counts["attempts"] > 0
    sql = (Path(__file__).resolve().parent.parent / "sql" / "analysis.sql").read_text()
    for block in sql.split("-- name: ")[1:]:
        warehouse.query(db, block.split("\n", 1)[1])              # every analysis query runs
    _, rows = warehouse.query(db, "SELECT shipped FROM runs")
    assert rows[0][0] >= 1


def test_claude_backend_maps_messages():
    from types import SimpleNamespace
    from taskforge.claude import ClaudeLLM
    from taskforge.llm import LLMError

    calls = []

    class FakeMessages:
        def __init__(self, stop="end_turn"):
            self.stop = stop

        async def create(self, **kw):
            calls.append(kw)
            return SimpleNamespace(stop_reason=self.stop,
                                   content=[SimpleNamespace(type="thinking"), SimpleNamespace(type="text", text="hi")],
                                   usage=SimpleNamespace(input_tokens=5, output_tokens=7))

    def client(stop="end_turn"):
        return SimpleNamespace(beta=SimpleNamespace(messages=FakeMessages(stop)), close=None)

    llm = ClaudeLLM(cache_dir=None, client=client())
    out = run(llm.complete([{"role": "system", "content": "S"}, {"role": "user", "content": "U"}]))
    assert out.text == "hi" and llm.usage.completion_tokens == 7
    kw = calls[0]
    assert kw["system"] == "S" and kw["messages"] == [{"role": "user", "content": "U"}]
    assert "temperature" not in kw and kw["model"] == "claude-opus-5-5" and kw["fallbacks"] == "default"
    with pytest.raises(LLMError):
        run(ClaudeLLM(cache_dir=None, client=client("refusal")).complete([{"role": "user", "content": "U"}]))
