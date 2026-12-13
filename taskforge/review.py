"""Quality review on top of the pipeline.

- audit:      an LLM judge checks that every hidden test follows from the prompt (fairness).
- grading:    a blind grading sheet of real model attempts, graded by a human and by an LLM
              judge on the same rubric, then compared (agreement, Cohen's kappa, and each
              grader against the hidden tests as ground truth).
- templates:  per-task review notes for a human reviewer to fill in.
"""

from __future__ import annotations

import asyncio
import csv
import json
import random
import re
from collections import Counter
from pathlib import Path

from .llm import LLMError
from .schema import Task

# --- fairness audit -------------------------------------------------------------

AUDIT_SYSTEM = """You review RL coding tasks for fairness. A task is fair only if a careful expert could pass
every hidden test from the prompt alone. You are strict and literal: a rule counts as stated only if the
prompt says it or it follows unambiguously from what the prompt says."""

AUDIT_USER = """Prompt shown to the solver:
<prompt>
{prompt}
</prompt>

Hidden tests:
```python
{tests}
```

For EACH test function, decide whether the behaviour it checks is stated in (or unambiguously implied by)
the prompt. Reply with one JSON object inside <audit> tags and nothing else:
<audit>{{"tests": [{{"name": "test_x", "follows": true, "rule": "the rule the test checks",
"gap": "what the prompt fails to say, or empty"}}], "summary": "one sentence"}}</audit>"""

_AUDIT_RE = re.compile(r"<audit>\s*(\{.*\})\s*</audit>", re.S)


def load_tasks(path: str | Path) -> list[Task]:
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    return [Task.from_dict(r["task"] if "task" in r and isinstance(r["task"], dict) else r) for r in rows]


async def audit_task(task: Task, judge) -> dict:
    messages = [{"role": "system", "content": AUDIT_SYSTEM},
                {"role": "user", "content": AUDIT_USER.format(prompt=task.prompt, tests=task.tests)}]
    try:
        completion = await judge.complete(messages, temperature=0.0, cache_key=f"audit:{task.task_id}",
                                          purpose="audit")
        m = _AUDIT_RE.search(completion.text)
        verdict = json.loads(m.group(1)) if m else None
    except (LLMError, json.JSONDecodeError) as e:
        return {"task_id": task.task_id, "error": f"{type(e).__name__}: {e}"[:300]}
    if not verdict or not isinstance(verdict.get("tests"), list):
        return {"task_id": task.task_id, "error": "unparseable judge reply"}
    unfair = [t for t in verdict["tests"] if not t.get("follows", True)]
    return {"task_id": task.task_id, "entry_point": task.entry_point, "fair": not unfair,
            "tests_checked": len(verdict["tests"]), "unfair_tests": unfair,
            "summary": verdict.get("summary", ""), "judge": judge.model}


async def audit_dataset(path: str | Path, judge, out: str | Path) -> dict:
    tasks = load_tasks(path)
    results = await asyncio.gather(*(audit_task(t, judge) for t in tasks))
    out = Path(out)
    out.write_text("".join(json.dumps(r) + "\n" for r in results))
    ok = [r for r in results if "error" not in r]
    return {"tasks": len(tasks), "audited": len(ok), "fair": sum(r["fair"] for r in ok),
            "flagged": [r["task_id"] for r in ok if not r["fair"]], "errors": len(results) - len(ok),
            "output": str(out)}


# --- grading: human vs LLM judge -------------------------------------------------

CRITERIA = ("correctness", "edge_cases", "spec_adherence", "readability")
RUBRIC = """# Grading rubric

Grade each attempt from the task prompt and the code only. Do not run it and do not look at test results:
the hidden tests are the ground truth we compare against afterwards.

Score each criterion 0, 1 or 2:

| Criterion | 0 | 1 | 2 |
|---|---|---|---|
| correctness | wrong on typical inputs | right on typical inputs, wrong somewhere | right on everything the prompt specifies |
| edge_cases | ignores the stated edge cases | handles some | handles every stated edge case and error |
| spec_adherence | changes the contract (name, types, errors) | minor deviations | follows the contract exactly |
| readability | hard to follow | acceptable | clear, idiomatic, no dead code |

Then give a verdict: `pass` if you believe it passes every hidden test, otherwise `fail`.
Use `notes` for the specific reason (the input you think breaks it).
"""

SHEET_COLUMNS = ("item_id", "task_id", *CRITERIA, "verdict", "notes")


def runs_of(run_dir: Path) -> list[tuple[Task, dict]]:
    pairs = []
    for line in (run_dir / "all_tasks.jsonl").read_text().splitlines():
        task = Task.from_dict(json.loads(line))
        for r in task.evaluation.get("runs", []):
            if r.get("status") == "ok" and r.get("code"):
                pairs.append((task, r))
    return pairs


def make_grading_sheet(run_dir: str | Path, out: str | Path, n: int = 30, seed: int = 0) -> dict:
    """Sample n attempts, balanced between passing and failing, as blind grading items."""
    run_dir, out = Path(run_dir), Path(out)
    pairs = runs_of(run_dir)
    passed = [p for p in pairs if p[1].get("solved")]
    failed = [p for p in pairs if not p[1].get("solved")]
    rng = random.Random(seed)
    rng.shuffle(passed), rng.shuffle(failed)
    half = n // 2
    pick = passed[:half] + failed[: n - min(half, len(passed))]
    pick = pick[:n]
    rng.shuffle(pick)

    (out / "items").mkdir(parents=True, exist_ok=True)
    key = []
    for i, (task, r) in enumerate(pick, 1):
        item_id = f"G{i:03d}"
        (out / "items" / f"{item_id}.md").write_text(
            f"# {item_id}\n\n## Task prompt\n\n{task.prompt}\n\n## Attempt\n\n```python\n{r['code'].strip()}\n```\n")
        key.append({"item_id": item_id, "task_id": task.task_id, "attempt": r["attempt"],
                    "passed_hidden_tests": bool(r.get("solved")),
                    "tests_passed": r.get("tests_passed"), "tests_total": r.get("tests_total")})
    (out / "RUBRIC.md").write_text(RUBRIC)
    (out / "answer_key.jsonl").write_text("".join(json.dumps(k) + "\n" for k in key))  # don't open before grading
    with open(out / "human_grades.csv", "w", newline="") as f:
        w = csv.DictWriter(f, SHEET_COLUMNS)
        w.writeheader()
        for k in key:
            w.writerow({"item_id": k["item_id"], "task_id": k["task_id"]})
    return {"items": len(key), "passing": sum(k["passed_hidden_tests"] for k in key), "dir": str(out)}


JUDGE_USER = """{rubric}

## Task prompt
{prompt}

## Attempt
```python
{code}
```

Reply with one JSON object inside <grade> tags and nothing else:
<grade>{{"correctness": 0, "edge_cases": 0, "spec_adherence": 0, "readability": 0,
"verdict": "pass or fail", "notes": "the specific reason"}}</grade>"""

_GRADE_RE = re.compile(r"<grade>\s*(\{.*\})\s*</grade>", re.S)


async def ai_grade(grading_dir: str | Path, judge) -> dict:
    d = Path(grading_dir)
    key = [json.loads(line) for line in (d / "answer_key.jsonl").read_text().splitlines()]

    async def one(k: dict) -> dict:
        item = (d / "items" / f"{k['item_id']}.md").read_text()
        prompt = item.split("## Task prompt", 1)[1].split("## Attempt", 1)[0].strip()
        code = item.split("```python", 1)[1].rsplit("```", 1)[0].strip()
        messages = [{"role": "user", "content": JUDGE_USER.format(rubric=RUBRIC, prompt=prompt, code=code)}]
        row = {"item_id": k["item_id"], "task_id": k["task_id"]}
        try:
            c = await judge.complete(messages, temperature=0.0, cache_key=f"grade:{k['item_id']}:{k['task_id']}",
                                     purpose="grade")
            m = _GRADE_RE.search(c.text)
            g = json.loads(m.group(1)) if m else {}
        except (LLMError, json.JSONDecodeError):
            g = {}
        row.update({c_: g.get(c_, "") for c_ in CRITERIA})
        row["verdict"] = str(g.get("verdict", "")).lower()
        row["notes"] = g.get("notes", "") if g else "judge error"
        return row

    rows = await asyncio.gather(*(one(k) for k in key))
    with open(d / "ai_grades.csv", "w", newline="") as f:
        w = csv.DictWriter(f, SHEET_COLUMNS)
        w.writeheader()
        w.writerows(rows)
    return {"graded": sum(r["verdict"] in ("pass", "fail") for r in rows), "items": len(rows),
            "judge": judge.model, "output": str(d / "ai_grades.csv")}


def cohen_kappa(a: list, b: list, weights: str | None = None) -> float | None:
    """Cohen's kappa; weights='quadratic' for ordinal scores (0/1/2)."""
    pairs = [(x, y) for x, y in zip(a, b) if x != "" and y != ""]
    if not pairs:
        return None
    cats = sorted({v for p in pairs for v in p})
    if len(cats) == 1:
        return 1.0
    idx = {c: i for i, c in enumerate(cats)}
    k, n = len(cats), len(pairs)

    def w(i, j):
        if weights == "quadratic":
            return (i - j) ** 2 / (k - 1) ** 2
        return 0.0 if i == j else 1.0

    obs = Counter((idx[x], idx[y]) for x, y in pairs)
    ra = Counter(idx[x] for x, _ in pairs)
    rb = Counter(idx[y] for _, y in pairs)
    observed = sum(w(i, j) * c for (i, j), c in obs.items()) / n
    expected = sum(w(i, j) * ra[i] * rb[j] for i in range(k) for j in range(k)) / (n * n)
    return round(1 - observed / expected, 3) if expected else None


def _read_sheet(path: Path) -> dict[str, dict]:
    with open(path, newline="") as f:
        return {r["item_id"]: r for r in csv.DictReader(f)}


def agreement_report(grading_dir: str | Path) -> dict:
    d = Path(grading_dir)
    key = {k["item_id"]: k for k in map(json.loads, (d / "answer_key.jsonl").read_text().splitlines())}
    human, ai = _read_sheet(d / "human_grades.csv"), _read_sheet(d / "ai_grades.csv")
    ids = [i for i in key if human.get(i, {}).get("verdict", "").strip() and ai.get(i, {}).get("verdict")]
    if not ids:
        raise ValueError("human_grades.csv has no verdicts yet: grade the items first")

    def col(sheet, c):
        return [str(sheet[i].get(c, "")).strip().lower() for i in ids]

    truth = ["pass" if key[i]["passed_hidden_tests"] else "fail" for i in ids]
    hv, av = col(human, "verdict"), col(ai, "verdict")
    result = {
        "items_compared": len(ids),
        "verdict_agreement": round(sum(x == y for x, y in zip(hv, av)) / len(ids), 3),
        "verdict_kappa": cohen_kappa(hv, av),
        "criteria_weighted_kappa": {c: cohen_kappa(col(human, c), col(ai, c), "quadratic") for c in CRITERIA},
        "human_vs_hidden_tests": round(sum(x == t for x, t in zip(hv, truth)) / len(ids), 3),
        "ai_vs_hidden_tests": round(sum(x == t for x, t in zip(av, truth)) / len(ids), 3),
        "disagreements": [
            {"item_id": i, "human": h, "ai": a, "hidden_tests": t,
             "human_notes": human[i].get("notes", ""), "ai_notes": ai[i].get("notes", "")}
            for i, h, a, t in zip(ids, hv, av, truth) if h != a
        ],
    }
    lines = ["# Human vs AI grading", "",
             f"Items compared: {result['items_compared']}", "",
             "| Measure | Value |", "|---|---|",
             f"| Verdict agreement (human = AI) | {result['verdict_agreement']:.0%} |",
             f"| Verdict Cohen's kappa | {result['verdict_kappa']} |",
             *(f"| {c} weighted kappa | {v} |" for c, v in result["criteria_weighted_kappa"].items()),
             f"| Human verdict matches hidden tests | {result['human_vs_hidden_tests']:.0%} |",
             f"| AI verdict matches hidden tests | {result['ai_vs_hidden_tests']:.0%} |", "",
             "## Disagreements", ""]
    for x in result["disagreements"]:
        lines.append(f"- **{x['item_id']}**: human {x['human']}, AI {x['ai']}, hidden tests {x['hidden_tests']}. "
                     f"Human: {x['human_notes'] or '-'} / AI: {x['ai_notes'] or '-'}")
    (d / "agreement.md").write_text("\n".join(lines) + "\n")
    (d / "agreement.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


# --- reviewer templates -----------------------------------------------------------

REVIEW_TEMPLATE = """# Review: `{entry_point}` ({task_id})

| Field | Value |
|---|---|
| Family | {family} |
| Solve rate | {solve_rate} ({solved}/{attempts}), 95% CI {ci} |
| Origin | {origin} |
| Tests | {n_tests} |

## Prompt (as shown to the solver)

{prompt}

## Where attempts failed

{failures}

## Reviewer notes

_To be written by the reviewer after reading the prompt, tests and golden solution._

- **Is the prompt complete and unambiguous?**
- **Does every test follow from the prompt?**
- **Why does the model fail?** (real difficulty vs a trick)
- **Is the golden solution clean and correct?**
- **Verdict:** ship / revise / drop, and why
"""


def write_review_templates(run_dir: str | Path, out: str | Path) -> list[str]:
    run_dir, out = Path(run_dir), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    written = []
    for line in (run_dir / "all_tasks.jsonl").read_text().splitlines():
        t = Task.from_dict(json.loads(line))
        if t.status != "ship":
            continue
        ev = t.evaluation
        fails = Counter(n for r in ev.get("runs", []) if not r.get("solved") for n in r.get("failing", []))
        origin = ("hardened from " + t.metadata["hardened_from"]) if t.metadata.get("hardened_from") else (
            "clarified from " + t.metadata["clarified_from"]) if t.metadata.get("clarified_from") else "generated"
        path = out / f"{t.task_id}.md"
        path.write_text(REVIEW_TEMPLATE.format(
            entry_point=t.entry_point, task_id=t.task_id, family=t.family, solve_rate=ev.get("solve_rate"),
            solved=ev.get("solved"), attempts=ev.get("attempts"), ci=ev.get("solve_rate_ci95"), origin=origin,
            n_tests=t.tests.count("def test_"), prompt=t.prompt,
            failures="\n".join(f"- `{n}`: failed in {c} attempts" for n, c in fails.most_common()) or "- none"))
        written.append(str(path))
    return written
