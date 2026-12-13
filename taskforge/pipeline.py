"""Orchestrates: generate -> validate (+repair) -> dedupe -> evaluate -> calibrate -> export."""

from __future__ import annotations

import asyncio
import json
import sys
import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .evaluate import evaluate
from .export import export_run
from .generate import GenerationError, Generator, load_seeds
from .llm import LLMError
from .metrics import calibrate, dedupe
from .schema import Task
from .validate import Validator

DEFAULT_SEEDS = Path(__file__).resolve().parent.parent / "seeds" / "topics.json"
HARDEN_LABELS = {"rewrite_harder", "drop_too_easy"}
CLARIFY_LABELS = {"drop_unsolved", "rewrite_easier"}


@dataclass
class Config:
    n: int = 10
    attempts: int = 10
    out_dir: Path = Path("runs")
    run_name: str | None = None
    seeds_path: Path = DEFAULT_SEEDS
    max_repairs: int = 2
    max_harden: int = 2
    clarify: bool = True
    clarify_min_partial: float = 0.6
    gen_temperature: float = 0.9
    solve_temperature: float = 0.8
    band: tuple[float, float] = (0.10, 0.30)
    drop_above: float = 0.80
    dedupe_threshold: float = 0.6
    extra: dict = field(default_factory=dict)


async def _gather(label: str, coros: list) -> list:
    """asyncio.gather with a live progress counter on stderr."""
    total, done = len(coros), 0

    async def wrap(coro):
        nonlocal done
        result = await coro
        done += 1
        print(f"\r[{label}] {done}/{total}", end="", file=sys.stderr, flush=True)
        return result

    results = await asyncio.gather(*(wrap(c) for c in coros))
    if total:
        print(file=sys.stderr)
    return results


async def run_pipeline(cfg: Config, gen_llm, solve_llm, sandbox) -> dict:
    t0 = time.monotonic()
    run_dir = Path(cfg.out_dir) / (cfg.run_name or time.strftime("%Y%m%d-%H%M%S"))
    seeds = load_seeds(cfg.seeds_path)
    generator = Generator(gen_llm, temperature=cfg.gen_temperature)
    validator = Validator(sandbox)
    rejections: Counter = Counter()
    failures: list[dict] = []
    repaired_ok = 0

    async def validate_repairing(task: Task) -> tuple[Task, int | None]:
        """Validate, sending failures back to the generator up to max_repairs times.
        Returns (task, repair rounds used) or (task, None) if it never validated."""
        for round_ in range(cfg.max_repairs + 1):
            report = await validator.validate(task)
            task.validation = report.to_dict()
            if report.ok:
                return task, round_
            if round_ == cfg.max_repairs:
                break
            try:
                task = await generator.repair(task, report.reason, report.details)
            except (GenerationError, LLMError):
                break
        task.status = f"rejected:{report.reason}"
        rejections[report.reason] += 1
        return task, None

    async def build(i: int) -> Task | None:
        nonlocal repaired_ok
        seed = seeds[i % len(seeds)]
        try:
            task = await generator.generate(seed, variation=i)
        except (GenerationError, LLMError) as e:
            reason = "bad_format" if isinstance(e, GenerationError) else "llm_error"
            rejections[reason] += 1
            failures.append({"seed": seed, "variation": i, "reason": reason, "details": str(e)[:300]})
            return None
        task, rounds = await validate_repairing(task)
        if rounds is not None:
            task.status = "valid"
            repaired_ok += rounds > 0
        return task

    built = [t for t in await _gather("generate+validate", [build(i) for i in range(cfg.n)]) if t]
    generated_count = len(built)  # hardened children are appended to `built` later
    valid = [t for t in built if t.status == "valid"]

    unique, duplicates = dedupe(valid, cfg.dedupe_threshold)
    for t in duplicates:
        t.status = "rejected:duplicate"
    rejections["duplicate"] += len(duplicates)

    evaluated: list[Task] = []

    async def evaluate_and_label(label: str, tasks: list[Task]) -> None:
        await _gather(label, [evaluate(t, solve_llm, sandbox, cfg.attempts, cfg.solve_temperature) for t in tasks])
        for t in tasks:
            rate = t.evaluation.get("solve_rate")
            t.status = "error:no_evaluation" if rate is None else calibrate(rate, *cfg.band, cfg.drop_above)
        evaluated.extend(tasks)

    await evaluate_and_label("evaluate", unique)

    # --- clarify: an unsolved task whose attempts nearly pass, failing the same tests each time,
    # usually has a rule the prompt never states. Rewrite only the prompt; tests and golden stay.
    def repeated_failures(task: Task) -> list[tuple[str, int]]:
        failed = [r for r in task.evaluation.get("runs", []) if r.get("status") == "ok" and not r.get("solved")]
        counts = Counter(name for r in failed for name in r.get("failing", []))
        floor = max(2, len(failed) // 2)
        return [(name, c) for name, c in counts.most_common(3) if c >= floor]

    async def clarify_one(parent: Task) -> Task | None:
        failing = repeated_failures(parent)
        if not failing or (parent.evaluation.get("mean_partial_credit") or 0) < cfg.clarify_min_partial:
            return None
        attempt = next((r["code"] for r in parent.evaluation["runs"]
                        if not r.get("solved") and r.get("code")), "")
        try:
            child = await generator.clarify(parent, failing, attempt)
        except (GenerationError, LLMError) as e:
            rejections["clarify_failed"] += 1
            failures.append({"clarifying": parent.task_id, "reason": "clarify_failed",
                             "details": f"{type(e).__name__}: {e}"[:300]})
            return None
        if child.prompt == parent.prompt:
            return None
        child.metadata.update(clarified_from=parent.task_id, clarified_tests=[n for n, _ in failing])
        parent.metadata["clarified_into"] = child.task_id
        report = await validator.validate(child)
        child.validation = report.to_dict()
        if not report.ok:
            child.status = f"rejected:{report.reason}"
            rejections[report.reason] += 1
            return child
        child.status = "valid"
        return child

    clarify_stats = {"attempted": 0, "valid": 0}
    clarified: list[Task] = []
    if cfg.clarify:
        parents = [t for t in unique if t.status in CLARIFY_LABELS]
        children = [c for c in await _gather("clarify", [clarify_one(p) for p in parents]) if c]
        built.extend(children)
        clarified = [c for c in children if c.status == "valid"]
        clarify_stats.update(attempted=len(children), valid=len(clarified))
        await evaluate_and_label("evaluate clarified", clarified)

    # --- harden loop: too-easy tasks are rewritten against the model's own passing solution
    async def harden_one(parent: Task, round_: int) -> Task | None:
        solved = next((r["code"] for r in parent.evaluation.get("runs", [])
                       if r.get("solved") and r.get("code")), None)
        if solved is None:
            return None
        try:
            child = await generator.harden(parent, solved, parent.evaluation["solve_rate"])
        except (GenerationError, LLMError) as e:
            rejections["harden_failed"] += 1
            failures.append({"hardening": parent.task_id, "round": round_, "reason": "harden_failed",
                             "details": f"{type(e).__name__}: {e}"[:300]})
            return None
        child.metadata.update(hardened_from=parent.task_id, harden_round=round_)
        for attempt in range(cfg.max_repairs + 1):
            child, rounds = await validate_repairing(child)
            if rounds is None:
                break
            # Cheap check before spending model calls: the solution that beat the parent must now fail.
            # If the function was renamed, alias it: a rename alone must not count as "harder".
            probe = solved
            if child.entry_point != parent.entry_point:
                probe = f"{solved}\n\n{child.entry_point} = {parent.entry_point}\n"
            previous = await sandbox.run(probe, child.tests)
            if not previous.all_passed:
                child.validation["checks"]["previous_solution_fails"] = f"pass ({previous.passed}/{previous.total})"
                child.status = "valid"
                break
            if attempt == cfg.max_repairs:
                child.status = "rejected:not_harder"
                rejections["not_harder"] += 1
                break
            try:
                child = await generator.repair(
                    child, "not_harder",
                    "The model's earlier passing solution still passes every test, so the task is not harder.\n"
                    "Add explicitly stated rules, with tests, that this solution fails:\n" + solved[:2500])
            except (GenerationError, LLMError):
                child.status = "rejected:not_harder"
                rejections["not_harder"] += 1
                break
        parent.metadata["hardened_into"] = child.task_id
        return child

    harden_stats = {"attempted": 0, "valid": 0}
    current = unique + clarified
    for round_ in range(1, cfg.max_harden + 1):
        parents = [t for t in current if t.status in HARDEN_LABELS]
        if not parents:
            break
        children = [c for c in await _gather(f"harden {round_}", [harden_one(p, round_) for p in parents]) if c]
        built.extend(children)
        current = [c for c in children if c.status == "valid"]
        harden_stats["attempted"] += len(parents)
        harden_stats["valid"] += len(current)
        await evaluate_and_label(f"evaluate hardened {round_}", current)
    clarify_stats["shipped"] = sum(t.status == "ship" and "clarified_from" in t.metadata for t in evaluated)
    harden_stats["shipped"] = sum(t.status == "ship" and "hardened_from" in t.metadata for t in evaluated)

    exported = export_run(run_dir, built)
    elapsed = time.monotonic() - t0
    labels = Counter(t.status for t in evaluated)
    report = {
        "run_dir": str(run_dir),
        "config": {k: (str(v) if isinstance(v, Path) else v) for k, v in asdict(cfg).items()},
        "funnel": {
            "requested": cfg.n,
            "generated": generated_count,
            "valid": len(valid),
            "valid_after_repair": repaired_ok,
            "unique": len(unique),
            "evaluated": sum(t.evaluation.get("solve_rate") is not None for t in evaluated),
            "shipped": exported["shipped"],
        },
        "clarify": clarify_stats,
        "harden": harden_stats,
        "rejections": dict(rejections),
        "calibration": dict(labels),
        "solve_rates": {
            t.task_id: {"entry_point": t.entry_point, "solve_rate": t.evaluation.get("solve_rate"),
                        "status": t.status, "hardened_from": t.metadata.get("hardened_from"),
                        "clarified_from": t.metadata.get("clarified_from"),
                        "ci95": t.evaluation.get("solve_rate_ci95")}
            for t in evaluated
        },
        "yield": round(exported["shipped"] / cfg.n, 3) if cfg.n else 0,
        "generator_usage": gen_llm.usage.to_dict(),
        "solver_usage": solve_llm.usage.to_dict(),
        "sandbox": {"backend": sandbox.name, "runs": sandbox.runs},
        "elapsed_sec": round(elapsed, 1),
        "generation_failures": failures,
    }
    (run_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def print_report(r: dict) -> None:
    f = r["funnel"]
    print("\n=== taskforge run ===")
    print(f"  output       {r['run_dir']}")
    print(f"  funnel       requested {f['requested']} -> generated {f['generated']} -> valid {f['valid']} "
          f"(repaired {f['valid_after_repair']}) -> unique {f['unique']} -> shipped {f['shipped']}")
    c = r.get("clarify", {})
    if c.get("attempted"):
        print(f"  clarify      attempted {c['attempted']} -> valid {c['valid']} -> shipped {c['shipped']}")
    h = r["harden"]
    print(f"  harden       attempted {h['attempted']} -> valid & harder {h['valid']} -> shipped {h['shipped']}")
    print(f"  rejections   {r['rejections'] or '-'}")
    print(f"  calibration  {r['calibration'] or '-'}")
    for task_id, s in r["solve_rates"].items():
        origin = (f"  (hardened from {s['hardened_from']})" if s["hardened_from"]
                  else f"  (clarified from {s['clarified_from']})" if s.get("clarified_from") else "")
        print(f"     {s['entry_point']:<22} {task_id:<28} solve {s['solve_rate']!s:<5} {s['status']}{origin}")
    g, s = r["generator_usage"], r["solver_usage"]
    print(f"  tokens       generator {g['prompt_tokens'] + g['completion_tokens']:,} "
          f"(cache hits {g['cache_hits']}), solver {s['prompt_tokens'] + s['completion_tokens']:,} "
          f"(cache hits {s['cache_hits']}), retries {g['retries'] + s['retries']}")
    print(f"  sandbox      {r['sandbox']['backend']}, {r['sandbox']['runs']} runs")
    print(f"  yield        {r['yield']:.0%} of requested tasks shipped, in {r['elapsed_sec']}s")
