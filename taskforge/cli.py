"""Command line: python -m taskforge run --llm fake --n 8"""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

from .llm import FakeLLM, GroqLLM, load_env_file
from .pipeline import DEFAULT_SEEDS, Config, print_report, run_pipeline
from .sandbox import make_sandbox
from .schema import Task
from .validate import Validator


def _build_llms(args):
    if args.llm == "fake":
        return FakeLLM("fake-generator"), FakeLLM("fake-target")
    if args.env_file:
        load_env_file(args.env_file)
    common = dict(concurrency=args.concurrency, cache_dir=None if args.no_cache else ".cache/llm")
    tpm = args.tpm_limit or None
    gen = GroqLLM(args.generator_model, reasoning_effort="medium", max_tokens=args.max_tokens, tpm_limit=tpm, **common)
    if args.target_provider == "claude":
        from .claude import ClaudeLLM
        model = args.target_model if args.target_model.startswith("claude-") else "claude-opus-5-5"
        solve = ClaudeLLM(model, effort=args.target_effort, **common)
    else:
        solve = GroqLLM(args.target_model, reasoning_effort=args.target_effort, tpm_limit=tpm, **common)
    return gen, solve


async def _run(args) -> None:
    gen, solve = _build_llms(args)
    sandbox = make_sandbox(args.sandbox, timeout=args.timeout)
    cfg = Config(
        n=args.n, attempts=args.attempts, out_dir=Path(args.out), run_name=args.name,
        seeds_path=Path(args.seeds), max_repairs=args.max_repairs, max_harden=args.max_harden, clarify=not args.no_clarify,
        band=(args.band_low, args.band_high),
    )
    try:
        report = await run_pipeline(cfg, gen, solve, sandbox)
    finally:
        await gen.aclose()
        await solve.aclose()
    print_report(report)


async def _validate(args) -> None:
    validator = Validator(make_sandbox(args.sandbox, timeout=args.timeout))
    for line in Path(args.path).read_text().splitlines():
        task = Task.from_dict(json.loads(line))
        report = await validator.validate(task)
        print(f"{task.task_id:<40} {'OK' if report.ok else 'FAIL ' + str(report.reason)}  {report.details[:120]}")


def _judge(args):
    if args.judge == "fake":
        raise SystemExit("the fake LLM cannot judge; use --judge groq or --judge claude")
    if args.env_file and Path(args.env_file).exists():
        load_env_file(args.env_file)
    if args.judge == "claude":
        from .claude import ClaudeLLM
        return ClaudeLLM(args.judge_model or "claude-opus-5-5", effort="medium")
    return GroqLLM(args.judge_model or "openai/gpt-oss-120b", reasoning_effort="medium", tpm_limit=8000)


def _review(args) -> None:
    from . import review, warehouse

    if args.cmd == "grade-sheet":
        print(json.dumps(review.make_grading_sheet(args.run_dir, args.out, n=args.n), indent=2))
    elif args.cmd == "review-templates":
        for path in review.write_review_templates(args.run_dir, args.out):
            print(path)
    elif args.cmd == "agreement":
        r = review.agreement_report(args.grading_dir)
        print(json.dumps({k: v for k, v in r.items() if k != "disagreements"}, indent=2))
        print(f"{len(r['disagreements'])} disagreements -> {Path(args.grading_dir) / 'agreement.md'}")
    elif args.cmd == "warehouse":
        print(json.dumps(warehouse.load(args.runs, args.db)))
        sql = Path(args.sql).read_text()
        for block in sql.split("-- name: ")[1:]:
            name, body = block.split("\n", 1)
            cols, rows = warehouse.query(args.db, body)
            print(f"\n== {name.strip()}")
            print("  " + " | ".join(cols))
            for row in rows:
                print("  " + " | ".join("-" if v is None else str(v) for v in row))
    else:
        async def go():
            judge = _judge(args)
            try:
                if args.cmd == "audit":
                    return await review.audit_dataset(args.path, judge, args.out)
                return await review.ai_grade(args.grading_dir, judge)
            finally:
                await judge.aclose()
        print(json.dumps(asyncio.run(go()), indent=2))


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line parser. Also used to generate docs/reference/cli.md."""
    p = argparse.ArgumentParser(prog="taskforge", description="Generate, validate and calibrate RL coding tasks.")
    sub = p.add_subparsers(dest="cmd", required=True)

    run = sub.add_parser("run", help="run the full pipeline")
    run.add_argument("--llm", choices=["groq", "fake"], default="fake")
    run.add_argument("--n", type=int, default=8, help="number of tasks to generate")
    run.add_argument("--attempts", type=int, default=10, help="target-model attempts per task")
    run.add_argument("--generator-model", default="openai/gpt-oss-120b")
    run.add_argument("--target-model", default="openai/gpt-oss-20b")
    run.add_argument("--target-provider", choices=["groq", "claude"], default="groq",
                     help="calibrate against a Groq-hosted model or Claude (ANTHROPIC_API_KEY or `ant auth login`)")
    run.add_argument("--target-effort", default="low", choices=["low", "medium", "high"])
    run.add_argument("--concurrency", type=int, default=4, help="max in-flight LLM calls per model")
    run.add_argument("--max-repairs", type=int, default=2)
    run.add_argument("--no-clarify", action="store_true", help="skip the prompt-clarify stage for near-miss unsolved tasks")
    run.add_argument("--tpm-limit", type=int, default=8000,
                     help="tokens/min limit of your Groq tier; requests shrink their completion budget to fit (0 = off)")
    run.add_argument("--max-tokens", type=int, default=8192,
                     help="generator completion budget; Groq's free tier counts it against an 8K tokens/min limit")
    run.add_argument("--max-harden", type=int, default=2, help="harden rounds for too-easy tasks (0 = off)")
    run.add_argument("--band-low", type=float, default=0.10)
    run.add_argument("--band-high", type=float, default=0.30)
    run.add_argument("--seeds", default=str(DEFAULT_SEEDS))
    run.add_argument("--out", default="runs")
    run.add_argument("--name", default=None, help="run directory name (default: timestamp)")
    run.add_argument("--env-file", default=".env")
    run.add_argument("--no-cache", action="store_true")

    val = sub.add_parser("validate", help="re-validate tasks from a JSONL file")
    val.add_argument("path")

    for sp in (run, val):
        sp.add_argument("--sandbox", choices=["auto", "docker", "subprocess"], default="auto")
        sp.add_argument("--timeout", type=float, default=10.0, help="seconds per sandbox run")

    def judge_opts(sp):
        sp.add_argument("--judge", choices=["groq", "claude"], default="groq")
        sp.add_argument("--judge-model", default=None)
        sp.add_argument("--env-file", default=".env")

    aud = sub.add_parser("audit", help="LLM judge: does every hidden test follow from the prompt?")
    aud.add_argument("path", help="dataset.jsonl")
    aud.add_argument("--out", default="audit.jsonl")
    judge_opts(aud)

    gs = sub.add_parser("grade-sheet", help="sample model attempts into a blind grading sheet")
    gs.add_argument("run_dir")
    gs.add_argument("--out", default="grading")
    gs.add_argument("--n", type=int, default=30)

    ag = sub.add_parser("ai-grade", help="have an LLM judge grade the sheet with the same rubric")
    ag.add_argument("grading_dir")
    judge_opts(ag)

    agr = sub.add_parser("agreement", help="compare human and AI grades (and both vs the hidden tests)")
    agr.add_argument("grading_dir")

    rt = sub.add_parser("review-templates", help="write a review note template per shipped task")
    rt.add_argument("run_dir")
    rt.add_argument("--out", default="examples/reviews")

    wh = sub.add_parser("warehouse", help="load runs into DuckDB and run the SQL analysis")
    wh.add_argument("--runs", default="runs")
    wh.add_argument("--db", default="taskforge.duckdb")
    wh.add_argument("--sql", default=str(Path(__file__).resolve().parent.parent / "sql" / "analysis.sql"))
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.cmd == "run" and args.llm == "groq" and args.env_file and not Path(args.env_file).exists():
        args.env_file = None
    if args.cmd in ("run", "validate"):
        asyncio.run(_run(args) if args.cmd == "run" else _validate(args))
    else:
        _review(args)


if __name__ == "__main__":
    main()
